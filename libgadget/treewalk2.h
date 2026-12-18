#ifndef _TREEWALK2_H_
#define _TREEWALK2_H_
/* This file contains the main header for the distributed treewalk.  */
#include <cstdint>
#include <string>
#include <omp.h>
#include <cmath>
#include <type_traits>
#include <vector>
#include "localtreewalk2.h"
#include "forcetree2.h"
#include "mpi.h"
#include "walltime.h"
#include "utils/mymalloc.h"
#include "utils/endrun.h"
#include "utils/system.h"
#include <ranges>
/* For the parallel execution policy.*/
#include <execution>
#include <algorithm>
#include <numeric>

#define MAXITER 400

/* This struct is returned by the ev_toptree. */
template<typename QueryType> struct ExportMemory2 {
    /* Export counter, size of the export table*/
    size_t Nexport = 0;
    /* Pointer to a particle export table.*/
    data_index * ExportTable = NULL;
    QueryType * ExportQueries = NULL;
    /* The number of exports to each task.*/
    std::vector<int64_t> Export_count;

    ExportMemory2(MPI_Comm comm)
    {
        /* Resize the count vector*/
        int NTask;
        MPI_Comm_size(comm, &NTask);
        Export_count.assign(NTask, 0);
    }

    ~ExportMemory2()
    {
        if(ExportQueries) {
            myfree(ExportQueries);
        }
        if(ExportTable)
            myfree(ExportTable);
    }
};

/* The memory allocation on the device and the host is a little complicated when USE_CUDA is enabled.
 * Here are the main arrays and where they live.
    Queries:
    - allocated in managed memory
    - Moved to the device and evaluated in ev_toptree and ev_primary, stays on the device.
    Results:
    - Allocated in managed memory
    - Filled (and thus paged in) on the device, in ev_primary.
    - Exports are reduced into it on CPU, moving it to CPU.
    - postprocesss into P on CPU.

    ExportQueries:
    - Allocated in managed memory
    - Filled on device in ev_toptree: moved to CPU and sent to MPI

    ExportResults:
    - Allocated in managed memory
    - Received from MPI on CPU
    - Reduced into Results on CPU, which moves Results to the CPU.

    ImportQueries:
    - Allocated on CPU: received from MPI
    - evaluated on device in ev_secondary.

    ImportResult:
    - Allocated in managed memory.
    - Filled and paged in in ev_secondary.
    - Sent to MPI on CPU

    A CUDA-aware MPI should be able to send managed memory directly from the device,
    without the initial transfer to CPU. This may or may not work in practice.
*/

#define COMM_RECV 1
#define COMM_SEND 0

/* This class wraps MPI_requests for the distributed part of the treewalk.
 * It allocates an array of requests, one for each task, and an array with the task index.
 * The requests are populated from the export lists in MPI_fill and MPI_wait waits for
 * all requests to be completed.
 *
 * The destructor waits() and then frees the memory.
 */
class CommBuffer
{
    public:
    char * databuf;
    std::vector<int> rqst_task;
    /* Needs a C-style flat memory array */
    MPI_Request * rdata_all;
    CommBuffer(): databuf(NULL), rdata_all(NULL) {}
    ~CommBuffer()
    {
        /* First wait until all comms are done */
        wait();
        free_databuf();
        if(rdata_all)
            myfree(rdata_all);
    }

    /* Free the data buffer. The caller must ensure that all communication using it is complete.*/
    void free_databuf(void)
    {
        if(!databuf)
            return;
        myfree(databuf);
        databuf = NULL;
    }

    /* Get the number of active requests. */
    size_t nrequest(void) const
    {
        return rqst_task.size();
    }
    /* Routine to send data to all tasks async. If receive is set, the routine receives data. The structure stores the requests.
     Empty tasks are skipped. Must allocate databuf first.*/
    void MPI_fill(const std::vector<int64_t>& cnts, MPI_Datatype type, const int receive, int tag, MPI_Comm comm)
    {
        int ThisTask;
        int NTask;
        MPI_Comm_rank(comm, &ThisTask);
        MPI_Comm_size(comm, &NTask);
        ptrdiff_t lb, elsize;
        MPI_Type_get_extent(type, &lb, &elsize);

        /* Loop over all tasks, counting the number of requests.*/
        for(int j = 1; j < NTask; j++)
        {
            int target = (ThisTask + j) % NTask;
            if(cnts[target] == 0) continue;
            rqst_task.push_back(target);
        }
        std::vector<int64_t> displs(cnts.size());
        std::exclusive_scan(cnts.begin(), cnts.end(), displs.begin(), 0L);

        rdata_all = mymalloc("MPI_requests", MPI_Request, rqst_task.size());
        /* Do Send/Recv over all non-trivial tasks*/
        for(size_t i = 0; i < rqst_task.size(); i++)
        {
            int target = rqst_task[i];
            if(receive == COMM_RECV) {
                MPI_Irecv(((char*) databuf) + elsize * displs[target], cnts[target],
                    type, target, tag, comm, &rdata_all[i]);
            }
            else {
                MPI_Isend(((char*) databuf) + elsize * displs[target], cnts[target],
                    type, target, tag, comm, &rdata_all[i]);
            }
        }
    }

    /* Waits for all the requests in the commbuffer to be complete*/
    void wait(void)
    {
        if(rdata_all)
            MPI_Waitall(rqst_task.size(), rdata_all, MPI_STATUSES_IGNORE);
    }
};

struct Greater_than_BunchSize
{
    int BunchSize;
    MYCUDAFN bool operator() (int i) const {
        return i >= BunchSize;
    }
};


template <typename QueryType>
class HasWorkPredicate {
public:
     const particle_data * parts;
     MYCUDAFN bool operator()(int i) const {
         return QueryType::haswork(parts[i]);
     }
};

/**
 * TreeWalk - Base class for tree-based particle interactions.
 *
 * This class provides the framework for walking a tree structure and
 * computing interactions between particles. Derived classes should override
 * the methods haswork and postprocess to implement specific physics (e.g., gravity, SPH).
 *
 * Usage:
 *   1. Derive from TreeWalk and override the required virtual methods
 *   2. Set tree, ev_label, type, and element sizes in the constructor
 *   3. Call treewalk_run() to execute the tree walk
 */
template <typename DerivedType, typename QueryType, typename ResultType, typename LocalTreeWalkType, typename LocalTopTreeWalkType, typename ParamType, typename OutputType, typename ForceTreeType>
class TreeWalk {
    /* The tree and both walks must agree on the node type. The walks are constructed from tree->get_nodes(),
     * so a mismatch would fail to compile anyway, but these asserts make the error message clear.*/
    static_assert(std::is_same_v<typename LocalTreeWalkType::node_type, typename ForceTreeType::node_type>,
                  "LocalTreeWalkType walks a different node type from the tree (e.g. a gravity walk on an hmax tree)");
    static_assert(std::is_same_v<typename LocalTopTreeWalkType::node_type, typename ForceTreeType::node_type>,
                  "LocalTopTreeWalkType walks a different node type from the tree");
public:
    /* A pointer to the force tree structure to walk.*/
    const ForceTreeType * const tree;

    /* name of the evaluator (used in printing messages) */
    const char * const ev_label;
    /* Note this is a reference so that the ParamType/OutputType destructor does not run during TreeWalk destruction,
     * which would free the underlying memory */
    const ParamType& priv;
    OutputType * output;
    /* Maximum size of the export buffer, set in the constructor.*/
    const size_t MaxExportBufferBytes;
    /* performance metrics */
    /* Wait for remotes to finish.*/
    double timewait1;
    /* Time spent in the toptree*/
    double timecomp0;
    /* This is the time spent in the primary local treewalk*/
    double timecomp1;
    /* This is the time spent in secondary treewalk computing for remote particles*/
    double timecomp2;
    /* Time spent in post-processing and reduction*/
    double timecomp3;
    /* Total number of exported particles
     * (Nexport is only the exported particles in the current export buffer). */
    int64_t Nexport_sum;
    /* Convenience variable for density. */
    size_t NExportTargets;
    /**
     * Constructor - initializes all members to safe defaults.
     * i_MaxExportBufferBytes is the maximum size in bytes of the buffer of exported queries:
     * if a rank has more exports than fit, the treewalk exports them in several passes.
     */
    TreeWalk(const char * const i_ev_label, const ForceTreeType * const i_tree, const ParamType& i_priv, OutputType * i_out, const size_t i_MaxExportBufferBytes = 3584*1024*1024L):
        tree(i_tree), ev_label(i_ev_label),
        priv(i_priv), output(i_out), MaxExportBufferBytes(i_MaxExportBufferBytes),
        timewait1(0), timecomp0(0), timecomp1(0), timecomp2(0), timecomp3(0),
        Nexport_sum(0), NExportTargets(0)
    {    }

    /* Construct the object which walks the local tree for a single query.
     * This is called once per query, from inside the OpenMP parallel region, on the rank
     * which owns the tree being walked. For an exported query that is the remote rank doing
     * the visiting, not the rank which owns the walking particle.
     *
     * Most treewalks send everything they compute back to the walking particle through the
     * ResultType. Override this in the derived TreeWalk for a walk which instead needs to store
     * information on the rank doing the visiting, for example because it modifies or records
     * the particles it finds. The override should pass a pointer to that storage (usually a
     * member of the OutputType) to the constructor of the LocalTreeWalkType, so that ngbiter can
     * write to it. That storage is shared between threads: either hand each walk
     * a per-thread slot (omp_get_thread_num() is valid here) or update it atomically.
     *
     * Only the CPU evaluators call this: the storage is host memory, so such a walk cannot run on the GPU.*/
    LocalTreeWalkType make_local_walk(const QueryType& input)
    {
        return LocalTreeWalkType(tree->get_nodes(), input);
    }

    /* Do the distributed tree walking. Warning: as this is a threaded treewalk,
     * it may call visit on particles more than once and in a noneterministic order.
     * Your module should behave correctly in this case!
     *
     * active_set : a list of indices of particles that walk the tree. If active_set is NULL,
     *              all (NumPart) particles are used. This is not the list of particles
     * in the tree, but the particles that do the walking.
     * size: length of the active set
     * particle_data parts: list of particles to use
     */
    void run(int * active_set, size_t size, particle_data * const parts, MPI_Comm comm)
    {
        double tstart, tend;
        tstart = second();

        int * WorkSet=NULL;
        int64_t WorkSetSize = build_queue(&WorkSet, active_set, size, parts);
        tend = second();
        timecomp3 += timediff(tstart, tend);
        run_on_queue(WorkSet, WorkSetSize, parts, comm);

        myfree(WorkSet);
    }

    /* Do the distributed tree walking. This assumes that the work queue has already been built.
     *
     * WorkSet : a list of indices of particles that walk the tree. If NULL,
     *              all (WorkSetSize) particles are used. This is not the list of particles
     * in the tree, but the particles that do the walking.
     * WorkSetSize: length of the active set
     * particle_data parts: list of particles to use
     */
    ResultType * run_on_queue(int * WorkSet, int64_t WorkSetSize, particle_data * const parts, MPI_Comm comm, bool postprocess=true)
    {
        LocalTreeWalkType::validate_tree(tree);
        Nexport_sum = 0;

        double tstart, tend;

        tstart = second();

        /* Build the queries from the particle table first, so we only need to read it once.
         * Allocate memory first, so that compute_bunchsize has a correct view of memory. */
        ResultType * results = mymanagedmalloc("Results", ResultType, WorkSetSize);
        QueryType * queries = mymanagedmalloc("Queries", QueryType, WorkSetSize);
        #pragma omp parallel for
        for(int64_t k = 0 ; k < WorkSetSize; k++) {
                const int i = WorkSet ? WorkSet[k] : k;
                /* Toptree never uses node list */
                new(&queries[k]) QueryType(parts[i], NULL, priv);
        }
        /* The queries are complete: on the GPU, start moving them to the device.*/
        static_cast<DerivedType *>(this)->ev_prefetch_queries(queries, WorkSetSize);
        tend = second();
        timecomp3 += timediff(tstart, tend);

        int64_t nmin, nmax, total;
        int NTask;
        MPI_Comm_size(comm, &NTask);
        MPI_Reduce(&WorkSetSize, &nmin, 1, MPI_INT64, MPI_MIN, 0, comm);
        MPI_Reduce(&WorkSetSize, &nmax, 1, MPI_INT64, MPI_MAX, 0, comm);
        MPI_Reduce(&WorkSetSize, &total, 1, MPI_INT64, MPI_SUM, 0, comm);
        message(0, "Treewalk %s: total part %ld max/MPI: %ld min/MPI: %ld balance: %g query %ld result %ld.\n",
            ev_label, total, nmax, nmin, (double)nmax/((total+0.001)/NTask), sizeof(QueryType), sizeof(ResultType));
        /* Print some balance numbers*/
        report_memory_usage(ev_label);

        /* Number of times we filled up our export buffer*/
        int Nexportfull = 0;
        int Ndone = 0;
        /* Start first iteration at the beginning*/
        int64_t WorkSetStart = 0;

        tstart = second();
        /* We count all exports before the main export loop. */
        int * exportcounts = static_cast<DerivedType *>(this)->ev_count_exports(queries, WorkSetSize);
        tend = second();
        timecomp0 += timediff(tstart, tend);

        /* Main loop that copies into the export table, then does primary and secondary evals. */
        do {
            tstart = second();

            if(Nexportfull > 0)
                message(0, "Toptree %s, iter %d. First particle %ld size %ld.\n", ev_label, Nexportfull, WorkSetStart, WorkSetSize);
            ExportMemory2<QueryType> exportlist(comm);
            /* First do the toptree and export particles for sending.*/
            WorkSetStart = static_cast<DerivedType *>(this)->ev_toptree(WorkSetStart, WorkSetSize, exportcounts, &exportlist, queries);
            /* Allreduce causes ranks to sync*/
            Ndone = ev_ndone(WorkSetStart < WorkSetSize, comm);
            /* Send the exported particle data */
            /* exports is allocated first, then imports*/
            CommBuffer exports;
            exports.databuf = mymanagedmalloc("ExportQuery", char, exportlist.Nexport * sizeof(QueryType));
            /* Transpose the export query list from being ordered by particle to being ordered by task for export and fill exportlist.Export_count*/
            std::vector<int> export_bufpos = ev_transpose_exports(exportlist, reinterpret_cast<QueryType*>(exports.databuf));

            CommBuffer imports;
            /* All processes sync via alltoall: posts sends and recvs*/
            std::vector<int64_t> Import_count = ev_send_recv_export_import(&exportlist, &exports, &imports, comm);
            NExportTargets = 0;
            for(auto excount : exportlist.Export_count)
                NExportTargets += (excount > 0);

            Nexport_sum += exportlist.Nexport;
            tend = second();
            timecomp0 += timediff(tstart, tend);
            /* Only do this on the first iteration, as we only need to do it once.*/
            tstart = second();
            if(Nexportfull == 0)
                static_cast<DerivedType *>(this)->template ev_visit<TREEWALK_PRIMARY>(queries, results, WorkSetSize, parts); /* do local particles and prepare export list */
            tend = second();
            timecomp1 += timediff(tstart, tend);
            /* Do processing of received particles. We implement a queue that
                * checks each incoming task in turn and processes them as they arrive.*/
            tstart = second();
            /* Posts recvs to get the export results (which are sent in ev_secondary).*/
            CommBuffer res_exports;
            ev_recv_export_result(&res_exports, &exportlist, comm);
            CommBuffer res_imports;
            ev_wait_secondary(&res_imports, &imports, Import_count, parts, comm);
            // report_memory_usage(ev_label);
            // Want to explicitly free the databuf early for this one so we free memory early.
            imports.free_databuf();
            tend = second();
            timecomp2 += timediff(tstart, tend);
            /* Now clear the sent data buffer, waiting for the send to complete.
                * This needs to be after the other end has called recv.*/
            tstart = second();
            res_exports.wait();
            /* Here the results array is summed and so ev_primary needs to be finished*/
            ev_reduce_export_result(results, &res_exports, &exportlist, export_bufpos);
            tend = second();
            timewait1 += timediff(tstart, tend);
            Nexportfull++;
            /* The destructors for the CommBuffers will fire at this point,
            * which means there is an implicit wait() */
            /* Free export memory in destructor of exportlist.*/
        } while(Ndone < NTask);

        /* GPU code needs to use cudaFree here. */
        static_cast<DerivedType *>(this)->ev_free_exports(exportcounts);

        myfree(queries);

        /* Reduce the results onto the particle table. By the end of the loop this
         * is the sum of the primary and secondary evals and only needs to be done once.*/
        tstart = second();

        /* Unconditionally do this on the CPU to avoid the particle table bouncing back and forth.*/
        if(postprocess) {
            ev_postprocess(WorkSet, WorkSetSize, results, parts);
        }
        tend = second();
        timecomp3 += timediff(tstart, tend);
        if(postprocess) {
                myfree(results);
                return NULL;
        }
        else
            return results;
    }

    void ev_postprocess(int * WorkSet, int64_t WorkSetSize, ResultType * results, particle_data * const parts)
    {
        #pragma omp parallel for
        for(int i = 0; i < WorkSetSize; i ++) {
            const int p_i = WorkSet ? WorkSet[i] : i;
            // /* Note that the results array is indexed like WorkSet*/
            output->postprocess(p_i, results[i], parts, &priv);
        }
    }

    /* Build the queue by calling the haswork function on each particle in the active_set.
     * Arguments:
     * active_set: these items have haswork called on them.
     * size: size of the active set.*/
    int64_t build_queue(int ** WorkSet, int * active_set, const size_t size, const particle_data * const Parts)
    {
        /* Explicitly deal with the case where the queue is zero and there is nothing to do.
         * Some OpenMP compilers (nvcc) seem to still execute the below loop in that case*/
        if(size == 0) {
            *WorkSet = mymanagedmalloc("ActiveQueue", int, 1);
            return size;
        }

        *WorkSet = mymanagedmalloc("ActiveQueue", int, size);
        HasWorkPredicate<QueryType> haswork{Parts};
        /* This is a standard stream compaction algorithm. It evaluates the haswork function
         * for every particle in the active set, stores the results in an array of flags, counts the non-zero flags,
         * and then scatters each particle integer to the right index in the final array. All is parallelized. */
        if(active_set) {
            auto end = std::copy_if(std::execution::par,
                active_set, active_set + size, *WorkSet, haswork);
            return end - *WorkSet;
        }
        else { // Need to handle this separately.
#ifndef __CUDACC__
            /* The GPU code has a counting_iterator from thrust which avoids allocating the memory. This is the C++20 equivalent.*/
            auto iota = std::views::iota(0, (int) size);
#else
            /* The CUDA compiler does not support std::views::iota at this time, and this header is included there.
             * The code is never executed on the GPU as the function is over-ridden.*/
            std::vector <int> iota(size);
            std::iota(iota.begin(), iota.end(), 0);
#endif
            auto end = std::copy_if(std::execution::par, iota.begin(), iota.end(), *WorkSet, haswork);

            return end - *WorkSet;
        }
    }

    /* Print some counters for a completed treewalk*/
    void print_stats(const std::string& walltimeprefix, MPI_Comm comm)
    {
        /* collect some timing information */
        double timeall = walltime_measure(WALLTIME_IGNORE);
        double timecomp = timecomp0 + timecomp1 + timecomp2 + timecomp3;

        walltime_add(walltimeprefix+"/WalkTop", timecomp0);
        walltime_add(walltimeprefix+"/WalkPrim", timecomp1);
        walltime_add(walltimeprefix+"/WalkSec", timecomp2);
        walltime_add(walltimeprefix+"/PostProc", timecomp3);
        walltime_add(walltimeprefix+"/Wait", timewait1);
        walltime_add(walltimeprefix+"/Misc", timeall - (timecomp + timewait1));

        int NTask;
        MPI_Comm_size(comm, &NTask);
        int64_t o_NExportTargets, Nexport;
        MPI_Reduce(&Nexport_sum, &Nexport, 1, MPI_INT64, MPI_SUM, 0, comm);
        MPI_Reduce(&NExportTargets, &o_NExportTargets, 1, MPI_INT64, MPI_SUM, 0, comm);
        message(0, "%s: average exports: %g avg target ranks: %g\n",
            ev_label, ((double) Nexport)/ NTask, ((double) o_NExportTargets)/ NTask);
        message(0, "%s: top: %g prim: %g sec: %g wait: %g postproc: %g\n", ev_label, timecomp0, timecomp1, timecomp2, timewait1, timecomp3);
    }

    /* Memory allowance for imports, as a multiple of the exports. The number of imports is not limited by bunch size.
     * In principle it could be much larger than Nexport if the tree is very imbalanced and many processors
     * all need to export to this one. In practice I have not seen this happen.*/
    static constexpr double ImportBufferBoost = 2;

    /* 7/9/24: The code segfaults if the send/recv buffer is larger than 4GB in size.
        * Likely a 32-bit variable is overflowing but it is hard to debug. Easier to enforce a maximum buffer size.*/
    size_t compute_bunchsize(void)
    {
        /*The amount of memory eventually allocated per tree buffer*/
        const size_t query_type_elsize = sizeof(QueryType);
        const size_t result_type_elsize = sizeof(ResultType);
        size_t bytesperbuffer = sizeof(struct data_index) + 2*query_type_elsize + result_type_elsize;
        /*This memory scales like the number of imports. In principle this could be much larger than Nexport
        * if the tree is very imbalanced and many processors all need to export to this one.*/
        bytesperbuffer += ceil(ImportBufferBoost * (query_type_elsize + result_type_elsize));
        /*Use all free bytes for the tree buffer, as in exchange. Leave some free memory for array overhead.*/
        size_t freebytes = mymalloc_freebytes();
        freebytes -= 4096 * 10 * bytesperbuffer;

        size_t BunchSize = (size_t) floor(((double)freebytes)/ bytesperbuffer);
        if(BunchSize * query_type_elsize > MaxExportBufferBytes)
            BunchSize = MaxExportBufferBytes / query_type_elsize;

        if(freebytes <= 4096 || BunchSize < 20) {
            endrun(1231245, "Not enough free memory to export particles: needed %ld bytes have %ld. Can export %ld\n", bytesperbuffer, freebytes, BunchSize);
        }
        return BunchSize;
    }

        /* This function does treewalk_run in a loop, allocating a queue to allow some particles to be redone.
    * This loop is used primarily in density estimation.*/
    void do_hsml_loop(int * queue, int64_t queuesize, particle_data * parts, MPI_Comm comm)
    {
        /* Build the first queue */
        double tstart = second();
        int * ReDoQueue = NULL;
        int64_t size = build_queue(&ReDoQueue, queue, queuesize, parts);
        double tend = second();
        this->timecomp3 += timediff(tstart, tend);
        /* Number of times the outer loop was run. */
        int Niteration = 0;
        /* we will repeat the whole thing for those particles where we didn't find enough neighbours */
        do {
            double maxnumngb = 0;
            double minnumngb = 1e60;

            int * CurQueue = ReDoQueue;
            /* ev_postprocess is not done in run_on_queue, instead, done in this loop*/
            ResultType * results = run_on_queue(CurQueue, size, parts, comm, false);

            tstart = second();
            output->verbose = (Niteration >= MAXITER - 5);
            /* Check which particles we need to repeat for. */
            int * todo = mymalloc("Particle_todo", int, size);
            #pragma omp parallel for reduction(max: maxnumngb) reduction(min: minnumngb)
            for(int i = 0; i < size; i ++) {
                const int p_i = CurQueue ? CurQueue[i] : i;
                todo[i] = -1;
                /* If we are done, postprocess returns 1, todo contains -1.
                 * If we need to repeat, postprocess returns 0, todo contains
                 * the new item to add to the redo queue*/
                if(0 == output->postprocess(p_i, results[i], parts, &priv))
                    todo[i] = p_i;
                /* If we are done repeating, update the hmax in the parent node,
                 * Only do this when gas particles are in the tree, since we only need
                 * it for a symmetric treewalk and that is just hydro and BH mergers.
                 * Do it only for types in the tree, and only for trees which store hmax.*/
                else if constexpr((LocalTreeWalkType::tree_mask & GASMASK) && std::is_same_v<typename ForceTreeType::node_type, HmaxNODE>)
                    if(LocalTreeWalkType::tree_mask & (1<<parts[p_i].Type))
                        tree->update_tree_hmax_father(p_i, parts[p_i].Pos, parts[p_i].Hsml);
                /* Needs to happen after postprocess is called*/
                double numngb = results[i].GetNumNgb();
                if(maxnumngb < numngb)
                    maxnumngb = numngb;
                if(minnumngb > numngb)
                    minnumngb = numngb;
            }
            myfree(results);

            ReDoQueue = mymanagedmalloc("ReDoQueue", int, size);
            /* Compact the redo queue to remove done items with todo = -1*/
            auto end = std::copy_if(std::execution::par, todo, todo + size, ReDoQueue, [](int p_i){return p_i >= 0;});
            tend = second();
            timecomp3 += timediff(tstart, tend);

            Niteration++;
            /* Now done with the current queue and the flags*/
            myfree(todo);
            myfree(CurQueue);
            size = end - ReDoQueue;

            /* We can stop if we are done.*/
            if(!MPIU_Any(size > 0, comm)) {
                myfree(ReDoQueue);
                break;
            }

            double minngb, maxngb;
            MPI_Reduce(&maxnumngb, &maxngb, 1, MPI_DOUBLE, MPI_MAX, 0, comm);
            MPI_Reduce(&minnumngb, &minngb, 1, MPI_DOUBLE, MPI_MIN, 0, comm);
            message(0, "Iter=%d Max ngb=%g, min ngb=%g\n", Niteration, maxngb, minngb);
    #ifdef DEBUG
            if(size > 0 && size < 10 && Niteration > 20 ) {
                int pp = ReDoQueue[0];
                message(1, "Remaining i=%d, t %d, pos %g %g %g, hsml: %g\n", pp, parts[pp].Type, parts[pp].Pos[0], parts[pp].Pos[1], parts[pp].Pos[2], parts[pp].Hsml);
            }
    #endif
            if(size > 0 && Niteration > MAXITER) {
                endrun(1155, "failed to converge density for %ld particles\n", size);
            }
        } while(1);
    };

private:
    /* Fill exportlist.Export_count and transpose the export query list from being ordered by particle
     * to being ordered by task for export.
     * Within each task the order of the export table is preserved: ev_reduce_export_result relies on this.
     * Export k goes to bufpos(k) = Exportoffset[task] + (number of earlier exports to the same task).
     * The bufpos of each export is saved in a vector and returned for use by ev_reduce_export_result.
     *
     * Parallel version: each thread takes one contiguous chunk of the export table, in thread order.
     * Each thread counts its exports to each task, then a scan over (task, thread) gives each thread
     * the first slot of its block within each task's block, and each thread scatters its chunk from there.
     * Earlier threads hold earlier exports, so bufpos is exactly that of a serial loop, for any thread count.*/
    std::vector<int> ev_transpose_exports(ExportMemory2<QueryType>& exportlist, QueryType * const export_queries)
    {
        const int64_t Nexport = exportlist.Nexport;
        const int64_t NTask = exportlist.Export_count.size();
        std::vector<int> export_bufpos(Nexport);
        /* thread_start[t * NTask + task]: first, the number of exports from thread t's chunk to task.
         * After the scan, the bufpos of the first of them.*/
        std::vector<int64_t> thread_start(omp_get_max_threads() * NTask);
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            const int nthreads = omp_get_num_threads();
            const int64_t kstart = Nexport * tid / nthreads;
            const int64_t kend = Nexport * (tid + 1) / nthreads;
            /* Count in a thread-local array: the rows of thread_start of different threads may share cache lines.*/
            std::vector<int64_t> mycount(NTask, 0);
            for(int64_t k = kstart; k < kend; k++) {
#ifdef DEBUG
                if(exportlist.ExportTable[k].Task < 0 || exportlist.ExportTable[k].Task >= NTask)
                    endrun(5, "export count at %ld of %ld is %d > NTask: %ld\n", k, Nexport, exportlist.ExportTable[k].Task, NTask);
#endif
                mycount[exportlist.ExportTable[k].Task]++;
            }
            std::copy(mycount.begin(), mycount.end(), thread_start.begin() + tid * NTask);
            #pragma omp barrier
            /* Exclusive scan in (task, thread) order, which is the send order. This also fills Export_count.*/
            #pragma omp single
            {
                int64_t offset = 0;
                for(int64_t task = 0; task < NTask; task++) {
                    const int64_t taskstart = offset;
                    for(int t = 0; t < nthreads; t++) {
                        const int64_t count = thread_start[t * NTask + task];
                        thread_start[t * NTask + task] = offset;
                        offset += count;
                    }
                    exportlist.Export_count[task] = offset - taskstart;
                }
            }
            /* Implicit barrier at the end of single.*/
            std::copy(thread_start.begin() + tid * NTask, thread_start.begin() + (tid + 1) * NTask, mycount.begin());
            for(int64_t k = kstart; k < kend; k++) {
                const int64_t bufpos = mycount[exportlist.ExportTable[k].Task]++;
                export_bufpos[k] = bufpos;
                /* Copy the query to the export buffer. Note the index of the queries list is the same as the index of the ExportTable */
                export_queries[bufpos] = exportlist.ExportQueries[k];
            }
        }
        return export_bufpos;
    }

    /* Hook called once the queries have been built on the host.
     * Nothing to do on the CPU: the GPU treewalk overrides this to prefetch them to the device.*/
    void ev_prefetch_queries(QueryType * queries, const int64_t WorkSetSize)
    {
    }

    void ev_free_exports(int * exportcounts)
    {
        myfree(exportcounts);
    }

    /* Perform evaluation of a chunk of queries and store the output in results.
     *
     * Arguments:
     * - QueryType queries: an array of querys sent from another rank for evaluation on the local tree.
     * - ResultType results: an array of results generated by walking the local tree, for returning to the original rank.
     * - WorkSetSize: number of queries to evaluate.
     * - parts: particle table to put at the roots of the tree.
     * */
    template <TreeWalkReduceMode mode>
    void ev_visit(QueryType * queries, ResultType * results, const int64_t WorkSetSize, particle_data * const parts)
    {
        /* We must schedule dynamically so that we have reduced imbalance.
        * We do not need to worry about the export buffer filling up.
        * Note the chunk size here has not been tuned: it was fixed at 100 when the
        * primary and secondary walks were merged into this function. Previously the
        * primary walk used a chunk of WorkSetSize / (4 * nthreads), clamped to [1, 100],
        * and the secondary walk was scheduled statically. A fixed chunk of 100 means
        * small work sets (fewer than about 100 * nthreads queries, such as small
        * import chunks or deep timebins) are spread over only a few threads.*/
        #pragma omp parallel for schedule(dynamic, 100)
        for(int64_t k = 0; k < WorkSetSize; k++) {
            /* Walk a copy of the query. Some walks reduce the search radius in the query as they find neighbours.
             * The stored queries must not change, because ev_toptree walks them again if the export buffer
             * fills up, and must find the same exports that ev_count_exports counted.
             * NOTE: this is not done on the GPU.*/
            QueryType input = queries[k];
            LocalTreeWalkType lv = static_cast<DerivedType *>(this)->make_local_walk(input);
            results[k] = lv.template visit<mode>(input, priv, parts);
        }
    }

    int * ev_count_exports(QueryType * queries, const int64_t WorkSetSize)
    {
        int * exportcounts = mymalloc("Export counts", int, WorkSetSize);
        /* Count all entries. */
        #pragma omp parallel
        {
            LocalTopTreeWalkType lv(tree->get_nodes(), tree->get_topleaves(), tree->get_topleaf_nodes(), tree->get_ntopleaves());
            #pragma omp for schedule(static)
            for(int64_t k = 0 ; k < WorkSetSize; k++) {
                /* Note index k is into the WorkSet and i is the particle.*/
                exportcounts[k] = lv.template toptree_visit<TOPTREE_COUNT>(queries[k], k, priv, NULL, NULL, 0);
            }
        }
        /* Parallel inclusive scan */
        std::inclusive_scan(std::execution::par, exportcounts, exportcounts+WorkSetSize, exportcounts);
        return exportcounts;
    }

    int64_t ev_toptree(const int64_t WorkSetStart, const int64_t WorkSetSize, int * exportcounts, ExportMemory2<QueryType> * const exportlist, QueryType * queries)
    {
        /* Adjust the indices for the restart */
        int64_t curSize = WorkSetSize - WorkSetStart;
        int exportoffset = 0;
        if(WorkSetStart > 0)
            exportoffset = exportcounts[WorkSetStart-1];
        /* Handle the no work case explicitly */
        if(curSize == 0) {
            exportlist->Nexport = 0;
            exportlist->ExportTable = mymalloc("DataIndexTable", data_index, 1);
            return WorkSetStart;
        }
        exportcounts = exportcounts + WorkSetStart;
        /* Note that the exportcount is built on the first iteration
         * and so the indices are off for the second one. */
        exportlist->Nexport = exportcounts[curSize-1] - exportoffset;
        int BunchSize = static_cast<DerivedType *>(this)->compute_bunchsize() + exportoffset;
        Greater_than_BunchSize gtrbunch{BunchSize};
        auto iter = std::find_if(std::execution::par, exportcounts, exportcounts+curSize,gtrbunch);
        if(iter != exportcounts + curSize) {
            curSize = iter - exportcounts;
            if(curSize == 0)
                endrun(5, "Not enough export space to make progress! lastsuc %ld\n", WorkSetStart);
            exportlist->Nexport = exportcounts[curSize-1] - exportoffset;
            message(1, "Tree export buffer full with %lu exports (%lu Mbytes). BunchSize %d. First particle %ld new start: %ld size %ld.\n",
                exportlist->Nexport, exportlist->Nexport*sizeof(QueryType)/1024/1024, BunchSize, WorkSetStart, WorkSetStart + curSize, WorkSetSize);
        }
        /* Note this is the sum including the current element. */
        exportlist->ExportTable = mymalloc("DataIndexTable", data_index, exportlist->Nexport);
        exportlist->ExportQueries = mymalloc("ExportQueries", QueryType, exportlist->Nexport);

        /* Now we run toptree_visit again with the export offsets to make the export table.
         * Likely most particles have zero exports, so this will be somewhat faster than the first run. */

    #pragma omp parallel
        {
            LocalTopTreeWalkType lv(tree->get_nodes(), tree->get_topleaves(), tree->get_topleaf_nodes(), tree->get_ntopleaves());

            #pragma omp for
            for(int64_t k = 0; k < curSize; k++) {
                int64_t nexport = exportcounts[k] - exportoffset;
                data_index * currentexport = exportlist->ExportTable;
                QueryType * currentexportquery = exportlist->ExportQueries;
                if(k > 0) {
                    currentexport = &exportlist->ExportTable[exportcounts[k-1] - exportoffset];
                    currentexportquery = &currentexportquery[exportcounts[k-1] - exportoffset];
                    nexport = exportcounts[k] - exportcounts[k-1];
                }
                /* With no exports we can skip evaluating this particle */
                if(nexport == 0)
                    continue;
                QueryType& input = queries[k + WorkSetStart];
                lv.template toptree_visit<TOPTREE_EXPORT>(input, k + WorkSetStart, priv, currentexport, currentexportquery, nexport);
            }
        }

        /* Start again with the next chunk not yet evaluated*/
        return WorkSetStart + curSize;
    }

    void ev_wait_secondary(CommBuffer * res_imports, CommBuffer * imports, const std::vector<int64_t>& Import_count, struct particle_data * const parts, MPI_Comm comm)
    {
        std::vector<int64_t> Importoffset(Import_count.size());
        std::exclusive_scan(Import_count.begin(), Import_count.end(), Importoffset.begin(), 0L);

        auto Nimport = Importoffset.back() + Import_count.back();

        MPI_Datatype type;
        MPI_Type_contiguous(sizeof(ResultType), MPI_BYTE, &type);
        MPI_Type_commit(&type);

        res_imports->databuf = mymanagedmalloc("ImportResult", char, Nimport * sizeof(ResultType));
        res_imports->rdata_all = mymalloc("Import Return Requests", MPI_Request, imports->nrequest());
        int * complete_array = mymalloc("completes", int, imports->nrequest());

        /* Test each request in turn until it completes*/
        while(res_imports->nrequest() < imports->nrequest()) {
            int complete_cnt = MPI_UNDEFINED;
            /* Check for some completed requests: note that cleanup is performed if the requests are complete.
                * There may be only 1 completed request, and we need to wait again until we have more.*/
            MPI_Waitsome(imports->nrequest(), imports->rdata_all, &complete_cnt, complete_array, MPI_STATUSES_IGNORE);
            /* This happens if all requests are MPI_REQUEST_NULL. It should never be hit*/
            if (complete_cnt == MPI_UNDEFINED)
                break;
            for(int j = 0; j < complete_cnt; j++) {
                const int i = complete_array[j];
                /* Note the task number index is not the index in the request array (some tasks were skipped because we have zero exports)! */
                const int task = imports->rqst_task[i];
                const int64_t nimports_task = Import_count[task];
                // message(1, "starting at %d with %d for iport %d task %d\n", Importoffset[task], Import_count[task], i, task);
                char * databufstart = imports->databuf + Importoffset[task] * sizeof(QueryType);
                char * dataresultstart = res_imports->databuf + Importoffset[task] * sizeof(ResultType);
                /* This sends each set of imports to a parallel for loop. This may lead to suboptimal resource allocation if only a small number of imports come from a processor.
                * If there are a large number of importing ranks each with a small number of imports, a better scheme could be to send each chunk to a separate openmp task.
                * However, each openmp task by default only uses 1 thread. One may explicitly enable openmp nested parallelism, but I think that is not safe,
                * or it would be enabled by default.*/
                static_cast<DerivedType *>(this)->template ev_visit<TREEWALK_GHOSTS>((QueryType *) databufstart, (ResultType *) dataresultstart, nimports_task, parts);
                /* Send the completed data back*/
                MPI_Isend(dataresultstart, nimports_task, type, task, 101923, comm, &res_imports->rdata_all[res_imports->nrequest()]);
                res_imports->rqst_task.push_back(task);
            }
        };
        myfree(complete_array);
        MPI_Type_free(&type);
        return;
    }

    /* Syncs via alltoall. Posts sends and recvs async. Allocates the buffer for import queries and returns ImportCounts. */
    std::vector<int64_t> ev_send_recv_export_import(ExportMemory2<QueryType> * exportlist, CommBuffer * exports, CommBuffer * imports, MPI_Comm comm)
    {
        MPI_Datatype type;
        MPI_Type_contiguous(sizeof(QueryType), MPI_BYTE, &type);
        MPI_Type_commit(&type);

        std::vector<int64_t> Import_count(exportlist->Export_count.size());

        /* Exchange the counts. Note this is synchronous so we need to ensure the toptree walk, which happens before this, is balanced.*/
        MPI_Alltoall(exportlist->Export_count.data(), 1, MPI_INT64, Import_count.data(), 1, MPI_INT64, comm);

        auto Nimport = std::reduce(Import_count.begin(), Import_count.end());
        imports->databuf = mymanagedmalloc("ImportQuery", char, Nimport * sizeof(QueryType));

        /* Post recvs before sends. This sometimes allows for a fastpath.*/
        imports->MPI_fill(Import_count, type, COMM_RECV, 101922, comm);

        exports->MPI_fill(exportlist->Export_count, type, COMM_SEND, 101922, comm);
        MPI_Type_free(&type);
        return Import_count;
    }

    /* Receive the export results */
    void ev_recv_export_result(CommBuffer * exportbuf, ExportMemory2<QueryType> * exportlist, MPI_Comm comm)
    {
        MPI_Datatype type;
        MPI_Type_contiguous(sizeof(ResultType), MPI_BYTE, &type);
        MPI_Type_commit(&type);
        /* Receives may be on device*/
        exportbuf->databuf = mymanagedmalloc("ExportResult", char, exportlist->Nexport * sizeof(ResultType));

        /* Post the receives first so we can hit a zero-copy fastpath.*/
        exportbuf->MPI_fill(exportlist->Export_count, type, COMM_RECV, 101923, comm);
        MPI_Type_free(&type);
        return;
    }

    /* Sum the returned export results into results, in parallel.
     * ExportTable is ordered by Index (ev_toptree writes the exports of work set entry k at the inclusive
     * scan exportcounts[k-1]), so the exports of one particle are a contiguous run. The first entry of each run sums
     * the whole run, serially and in export table order. This means there are no write races and
     * the additions are done in the same order as a serial loop over the export table.*/
    void ev_reduce_export_result(ResultType * results, CommBuffer * exportbuf, const ExportMemory2<QueryType> * const exportlist, const std::vector<int>& export_bufpos)
    {
        const int64_t Nexport = exportlist->Nexport;
        if((int64_t) export_bufpos.size() != Nexport)
            endrun(8, "Export permutation has %lu entries, expected %ld\n", export_bufpos.size(), Nexport);
        const ResultType * const recvbuf = reinterpret_cast<const ResultType *>(exportbuf->databuf);
        const data_index * const ExportTable = exportlist->ExportTable;
        #pragma omp parallel for schedule(static)
        for(int64_t k = 0; k < Nexport; k++) {
            /* Note this is the index into the WorkSet (and thus results and queries) and not the particle table*/
            const int place = ExportTable[k].Index;
            /* Not the start of a run: the thread with the start of the run does this entry.*/
            if(k > 0 && ExportTable[k-1].Index == place)
                continue;
#ifdef DEBUG
            if(k > 0 && ExportTable[k-1].Index > place)
                endrun(8, "Export table is not sorted by work set index at %ld: %d > %d\n", k, ExportTable[k-1].Index, place);
#endif
            ResultType res = results[place];
            for(int64_t kk = k; kk < Nexport && ExportTable[kk].Index == place; kk++) {
                const int curbuf = export_bufpos[kk];
#ifdef DEBUG
                if(res.ID != recvbuf[curbuf].ID)
                    endrun(8, "Error in communication target %d from buf %d: IDs mismatch %ld %ld\n", place, curbuf, res.ID, recvbuf[curbuf].ID);
#endif
                res += recvbuf[curbuf];
            }
            results[place] = res;
        }
    }

    /* Checks whether all tasks have finished iterating */
    int ev_ndone(const int BufferFullFlag, MPI_Comm comm)
    {
        int ndone;
        int done = !(BufferFullFlag);
        MPI_Allreduce(&done, &ndone, 1, MPI_INT, MPI_SUM, comm);
        return ndone;
    }
};

/* This function find the closest index in the multi-evaluation list of hsml and numNgb, update left and right bound, and return the new hsml */
inline double
ngb_narrow_down(double *right, double *left, const double *radius, const double *numNgb, int maxcmpt, int desnumngb, int *closeidx, double BoxSize)
{
    int j;
    int close = 0;
    double ngbdist = fabs(numNgb[0] - desnumngb);
    for(j = 1; j < maxcmpt; j++){
        double newdist = fabs(numNgb[j] - desnumngb);
        if(newdist < ngbdist){
            ngbdist = newdist;
            close = j;
        }
    }
    if(closeidx)
        *closeidx = close;

    for(j = 0; j < maxcmpt; j++){
        if(numNgb[j] < desnumngb)
            *left = radius[j];
        if(numNgb[j] > desnumngb){
            *right = radius[j];
            break;
        }
    }

    double hsml = radius[close];

    if(*right > 0.99 * BoxSize){
        double dngbdv = 0;
        if(maxcmpt > 1 && (radius[maxcmpt-1]>radius[maxcmpt-2]))
            dngbdv = (numNgb[maxcmpt-1]-numNgb[maxcmpt-2])/(pow(radius[maxcmpt-1],3) - pow(radius[maxcmpt-2],3));
        /* Increase hsml by a maximum factor to avoid madness. We can be fairly aggressive about this factor.*/
        double newhsml = 4 * hsml;
        if(dngbdv > 0) {
            double dngb = (desnumngb - numNgb[maxcmpt-1]);
            double newvolume = pow(hsml,3) + dngb / dngbdv;
            if(pow(newvolume, 1./3) < newhsml)
                newhsml = pow(newvolume, 1./3);
        }
        hsml = newhsml;
    }
    if(hsml > *right)
        hsml = *right;

    if(*left == 0) {
        /* Extrapolate using volume, ie locally constant density*/
        double dngbdv = 0;
        if(radius[1] > radius[0])
            dngbdv = (numNgb[1] - numNgb[0]) / (pow(radius[1],3) - pow(radius[0],3));
        /* Derivative is not defined for minimum, so use 0.*/
        if(maxcmpt == 1 && radius[0] > 0)
            dngbdv = numNgb[0] / pow(radius[0],3);

        if(dngbdv > 0) {
            double dngb = desnumngb - numNgb[0];
            double newvolume = pow(hsml,3) + dngb / dngbdv;
            hsml = pow(newvolume, 1./3);
        }
    }
    if(hsml < *left)
        hsml = *left;

    return hsml;
}

#endif
