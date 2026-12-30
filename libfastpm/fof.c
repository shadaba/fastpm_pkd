#include <string.h>
#include <stdlib.h>
#include <mpi.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <kdcount/kdtree.h>

#include <fastpm/libfastpm.h>

#include <fastpm/prof.h>
#include <fastpm/logging.h>
#include <fastpm/store.h>

#include <fastpm/fof.h>
#include "pmghosts.h"
#include "fof_slabs.h"

//#define FASTPM_FOF_DEBUG

struct FastPMFOFFinderPrivate {
    int ThisTask;
    int NTask;
    double * boxsize;
    MPI_Comm comm;
    PMGhostData * pgd;
    KDTree tree;
    KDNode * root;
};

/* creating a kdtree struct
 * for store with np particles starting from start.
 * */
static double
_kd_cast_float(void * p)
{
    return *(float *) p;
}

struct KDTreeNodeBuffer {
    void * mem;
    void * base;
    char * ptr;
    char * end;
    struct KDTreeNodeBuffer * prev;
};


static void *
_kdtree_buffered_malloc(void * userdata, size_t size)
{
    struct KDTreeNodeBuffer ** pbuffer = (struct KDTreeNodeBuffer**) userdata;

    struct KDTreeNodeBuffer * buffer = *pbuffer;

    if(buffer->base == NULL || buffer->ptr + size >= buffer->end) {
        struct KDTreeNodeBuffer * newbuffer = malloc(sizeof(newbuffer[0]));
        newbuffer->mem = buffer->mem;
        size_t newsize = 1024 * 1024 * 32; /* 32 MB for each block */
        if(newsize < size) {
            newsize = size;
        }
        newbuffer->base = fastpm_memory_alloc(buffer->mem, "KDTreeBase", newsize, FASTPM_MEMORY_STACK);
        newbuffer->ptr = newbuffer->base;
        newbuffer->end = newbuffer->base + newsize;
        newbuffer->prev = buffer;

        *pbuffer = newbuffer;
        buffer = newbuffer;
    }

    void * r = buffer->ptr;
    buffer->ptr += size;
    return r;
}

static void
_kdtree_buffered_free(void * userdata, size_t size, void * ptr)
{
    /* do nothing; */
}

static 
KDNode *
_create_kdtree (KDTree * tree, int thresh,
    FastPMStore ** stores, int nstore,
    double boxsize[], int use_mask, int build)
{
    /* if boxsize is NULL the tree will be non-periodic. */
    /* the allocator; started empty. */
    struct KDTreeNodeBuffer ** pbuffer = malloc(sizeof(void*));
    struct KDTreeNodeBuffer * headbuffer = malloc(sizeof(headbuffer[0]));
    *pbuffer = headbuffer;

    headbuffer->mem = stores[0]->mem;
    headbuffer->base = NULL;
    headbuffer->prev = NULL;

    int s;
    ptrdiff_t i;

    tree->userdata = pbuffer;

    tree->input.dims[0] = 0;

    for(s = 0; s < nstore; s ++) {
        tree->input.dims[0] += stores[s]->np;
    }

    tree->input.dims[1] = 3;

    FastPMParticleMaskType * active = NULL;
    if(tree->input.dims[0] < stores[0]->np_upper) {
        /* if the first store is big enough, use it for the tree */
        tree->input.buffer = (void*) &stores[0]->x[0][0];
        if(use_mask) {
            active = &stores[0]->mask[0];
        }
    } else {
        /* otherwise, allocate a big buffer and make a copy */

        /* Note that we do not compact the array because we want to ensure
         * the index used by kd_fof's head agrees with FastPM's. */
        tree->input.buffer = _kdtree_buffered_malloc(pbuffer,
                    tree->input.dims[0] * sizeof(stores[0]->x[0]));
        memcpy(tree->input.buffer, &stores[0]->x[0][0], stores[0]->np * sizeof(stores[0]->x[0]));
        if(use_mask) {
            active = _kdtree_buffered_malloc(pbuffer,
                        tree->input.dims[0] * sizeof(active[0]));
            memcpy(active, &stores[0]->mask[0], stores[0]->np * sizeof(stores[0]->mask[0]));
        }
    }

    i = stores[0]->np;

    /* copy the other positions to the base pointer. */
    for(s = 1; s < nstore; s ++) {
        memcpy(((char*) tree->input.buffer) + i * sizeof(stores[0]->x[0]),
                &stores[s]->x[0][0],
                stores[s]->np * sizeof(stores[0]->x[0]));
        if(use_mask) {
            memcpy(((char*) active) + i * sizeof(stores[0]->mask[0]),
                &stores[s]->mask[0],
                stores[s]->np * sizeof(stores[0]->mask[0])
            );
        }
        i = i + stores[s]->np;
    }

    tree->input.strides[0] = sizeof(stores[0]->x[0]);
    tree->input.strides[1] = sizeof(stores[0]->x[0][0]);
    tree->input.elsize = sizeof(stores[0]->x[0][0]);
    /* kdcount reads elements as double unless given a cast: float positions (FASTPM_POS_PRECISION=32) need one */
    tree->input.cast = sizeof(stores[0]->x[0][0]) == sizeof(float) ? _kd_cast_float : NULL;

    tree->ind = _kdtree_buffered_malloc(pbuffer, tree->input.dims[0] * sizeof(tree->ind[0]));
    ptrdiff_t j;
    for(i = 0, j = 0; i < tree->input.dims[0]; i ++) {
        if(!use_mask || active[i]) {
            tree->ind[j] = i;
            j++;
        }
    }
    tree->ind_size = j;

    tree->malloc = _kdtree_buffered_malloc;
    tree->free = _kdtree_buffered_free;

    tree->thresh = thresh;

    tree->boxsize = boxsize;

    fastpm_info("Creating KDTree for %td particles\n", tree->ind_size);
    if(!build) return NULL;   /* the input only: fof_slabs.c builds its own trees */
    KDNode * root = kd_build(tree);
    fastpm_info("Created KDTree with %td nodes for %td particles\n", tree->size, tree->ind_size);
    return root;
}

void 
_free_kdtree (KDTree * tree, KDNode * root)
{
    if(root) kd_free(root);
    struct KDTreeNodeBuffer * buffer, *q, **pbuffer = tree->userdata;

    for(buffer = *pbuffer; buffer; buffer = q) {
        if(buffer->base)
            fastpm_memory_free(buffer->mem, buffer->base);
        q = buffer->prev;
        free(buffer);
    }
    free(pbuffer);
}

static int
FastPMTargetFOF(FastPMStore * store, ptrdiff_t i, void * userdata);

void
fastpm_fof_init(FastPMFOFFinder * finder, double max_linkinglength,
                FastPMStore * p, PM * pm)
{
    finder->priv = malloc(sizeof(FastPMFOFFinderPrivate));
    finder->p = p;
    finder->pm = pm;

    if (finder->periodic)
        finder->priv->boxsize = pm_boxsize(pm);
    else
        finder->priv->boxsize = NULL;

    finder->priv->comm = pm_comm(pm);
    MPI_Comm comm = finder->priv->comm;
    MPI_Comm_rank(comm, &finder->priv->ThisTask);
    MPI_Comm_size(comm, &finder->priv->NTask);

    /* only do wrapping for periodic data */
    if(finder->priv->boxsize)
        fastpm_store_wrap(p, finder->priv->boxsize);

    double npmax, npmin, npstd, npmean;

    MPIU_stats(comm, p->np, "<->s", &npmin, &npmean, &npmax, &npstd);

    fastpm_info("load balance before fof decompose : min = %g max = %g mean = %g std = %g\n",
        npmin, npmax, npmean, npstd
        );

#if 1
    /* still route particles to the pm pencils as if they are periodic. */
    /* should still work (albeit use crazy memory) if we skip this. */
    if(0 != fastpm_store_decompose(p,
                (fastpm_store_target_func) FastPMTargetFOF, pm, comm)
    ) {
        fastpm_raise(-1, "out of storage space decomposing for FOF\n");
    }
#endif
    MPIU_stats(comm, p->np, "<->s", &npmin, &npmean, &npmax, &npstd);

    fastpm_info("load balance after fof decompose : min = %g max = %g mean = %g std = %g\n",
        npmin, npmax, npmean, npstd
        );

    /* create ghosts mesh size is usually > ll so we are OK here. */
    double below[3], above[3];

    int d;
    for(d = 0; d < 3; d ++) {
        /* bigger padding reduces number of iterations */
        below[d] = -max_linkinglength * 1;
        above[d] = max_linkinglength * 1;
    }

    PMGhostData * pgd = pm_ghosts_create_full(pm, p,
            COLUMN_MASK | COLUMN_POS | COLUMN_ID | COLUMN_MINID,
            below, above
        );

    pm_ghosts_send(pgd, COLUMN_POS);
    pm_ghosts_send(pgd, COLUMN_ID);

    finder->priv->pgd = pgd;

    #ifdef FASTPM_FOF_DEBUG
    fastpm_ilog(INFO, "Rank %d has %td particles including ghost\n", finder->priv->ThisTask, np_and_ghosts);
    #endif

}


static int
_merge(uint64_t * src, ptrdiff_t isrc, uint64_t * dest, ptrdiff_t idest, ptrdiff_t * head)
{
    int merge = 0;
    ptrdiff_t j = head[idest];
    if(src[isrc] < dest[j]) {
        merge = 1;
    }

    if(merge) {
        dest[j] = src[isrc];
    }
    return merge;
}

struct reduce_fof_data {
    ptrdiff_t * head;
    size_t nmerged;
};

static void
FastPMReduceFOF(FastPMStore * src, ptrdiff_t isrc, FastPMStore * dest, ptrdiff_t idest, int ci, void * userdata)
{

    struct reduce_fof_data * data = userdata;

    data->nmerged += _merge(src->minid, isrc, dest->minid, idest, data->head);
}


/* minid[j] = min(minid[j], v) for concurrent callers (a compare-and-swap loop); 1 if it lowered minid[j] */
static int
_atomic_min_u64(uint64_t * a, uint64_t v)
{
    uint64_t cur = __atomic_load_n(a, __ATOMIC_RELAXED);
    while(v < cur) {
        if(__atomic_compare_exchange_n(a, &cur, v, 1, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) return 1;
    }
    return 0;
}

/* nth > 1 (the threaded local FOF, whose roots are canonical: head[i] is the root of i's group, and head[r] = r):
 * the loops over the particles on nth threads. The local reduction takes each group's minimum at its root with
 * atomic minima, the minimum whatever the order; the other loops read the roots and write their own entries. */
static void
_fof_global_merge(
    FastPMFOFFinder * finder,
    FastPMStore * p,
    PMGhostData * pgd,
    uint64_t * minid,
    ptrdiff_t * head,
    int nth
)
{
    ptrdiff_t i;
    if(nth < 1) nth = 1;
    const ptrdiff_t npg = p->np + pgd->p->np;

    MPI_Comm comm = finder->priv->comm;

    size_t npmax = p->np;

    MPI_Allreduce(MPI_IN_PLACE, &npmax, 1, MPI_LONG, MPI_MAX, comm);

    /* initialize minid, used as a global tag of groups as we merge */
#pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1)
    for(i = 0; i < p->np; i ++) {
        /* assign unique ID to each particle; could use a better scheme with true offsets */
        minid[i] = finder->tags ? finder->tags[i] : i + finder->priv->ThisTask * npmax;
        #ifdef FASTPM_FOF_DEBUG
        /* for debugging, overwrite the previous unique ID with the true ID of particles */
        minid[i] = p->id[i];
        #endif
    }

    /* send minid */
    p->minid = minid; /* only send up to p->np */
    pm_ghosts_send(pgd, COLUMN_MINID);
    p->minid = NULL;

    /* copy over to minid for storage; FIXME: allow overriding  */
#pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1)
    for(i = 0; i < pgd->p->np; i ++) {
        minid[i + p->np] = pgd->p->minid[i];
    }

    /* reduce the minid of the head items according to the local connection. */

    if(nth > 1) {
        /* one pass: head[i] is the root, so every member's value reaches its root's minimum (a second pass would
         * find nothing more, as the loop below does) */
#pragma omp parallel for schedule(static) num_threads(nth)
        for(i = 0; i < npg; i ++) {
            if(head[i] != i) _atomic_min_u64(&minid[head[i]], minid[i]);
        }
    } else
    while(1) {
        size_t nmerge = 0;
        for(i = 0; i < p->np + pgd->p->np; i ++) {
            nmerge += _merge(minid, i, minid, i, head);
        }
        if(nmerge == 0) break;
    }

#ifdef FASTPM_FOF_DEBUG
    {
        FILE * fp = fopen(fastpm_strdup_printf("dump-pos-%d.f8", finder->priv->ThisTask), "w");
        fwrite(p->x, p->np, sizeof(double) * 3, fp);
        fwrite(pgd->p->x, pgd->p->np, sizeof(double) * 3, fp);
        fclose(fp);
    }
    {
        FILE * fp = fopen(fastpm_strdup_printf("dump-id-%d.f8", finder->priv->ThisTask), "w");
        fwrite(p->id, p->np, sizeof(int64_t), fp);
        fwrite(pgd->p->id, pgd->p->np, sizeof(int64_t) * 3, fp);
        fclose(fp);
    }

#endif
    int iter = 0;

    while(1) {

        /* prepare the communication buffer, every ghost has
         * the minid and task of the current head. such that
         * they will connect to the other ranks correctly */

#pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1)
        for(i = 0; i < pgd->p->np; i ++) {
            pgd->p->minid[i] = minid[head[i + p->np]];
        }

        /* at this point all items on ghosts have local minid and task, ready to reduce */

        struct reduce_fof_data data = {
            .head = head,
            .nmerged = 0,
        };

        /* merge ghosts into the p, reducing the MINID on p */

        p->minid = minid; /* only update up to p->np */
        pm_ghosts_reduce(pgd, COLUMN_MINID, FastPMReduceFOF, &data);
        p->minid = NULL;

        size_t nmerged = data.nmerged;

        /* at this point all items on p->fof with head[i] = i have present minid and task */

        MPI_Allreduce(MPI_IN_PLACE, &nmerged, 1, MPI_LONG, MPI_SUM, comm);

        MPI_Barrier(comm);

        fastpm_info("FOF reduction iteration %d : merged %td crosslinks\n", iter, nmerged);

        if(nmerged == 0) break;

        ptrdiff_t broken = -1;
#pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1) reduction(max:broken)
        for(i = 0; i < p->np + pgd->p->np; i ++) {
            if(minid[i] < minid[head[i]] && i > broken) broken = i;
        }
        if(broken >= 0) {
            fastpm_raise(-1, "p->fof invariance is broken i = %td np = %td\n", broken, p->np);
        }

        iter++;
    }

    /* previous loop only updated head[i]; now make sure every particles has the correct minid. */
    if(nth > 1) {
        /* the roots keep theirs (head[r] = r); the others copy their root's */
#pragma omp parallel for schedule(static) num_threads(nth)
        for(i = 0; i < npg; i ++) {
            if(head[i] != i) minid[i] = minid[head[i]];
        }
    } else
    for(i = 0; i < p->np + pgd->p->np; i ++) {
        minid[i] = minid[head[i]];
    }

    #ifdef FASTPM_FOF_DEBUG
    {
    for(i = 0; i < p->np + pgd->p->np ; i ++) {
        uint64_t id = i <p->np?p->id[i]:pgd->p->id[i - p->np];
        if(minid[i] == 88) {
            fastpm_ilog(INFO, "%d MINID == %ld ID = %ld headminid == %ld i = %td / %td head=%td", finder->priv->ThisTask,
                minid[i], id, minid[head[i]], i, p->np, head[i]);
        }
        if(id == 88 || id == 96 || id == 152 || id == 160) {
            fastpm_ilog(INFO, "%d MINID == %ld ID = %ld headminid == %ld i = %td / %td head=%td", finder->priv->ThisTask,
                minid[i], id, minid[head[i]], i, p->np, head[i]);
        }
    }
    }
    #endif
}

/* set head[i] to hid. On nth threads (the FOF threads of the rank): the counts and flags of a group are set at its
 * root with atomic updates (integer counts and flags: the same values in any order), and the halo indices are
 * numbered in index order by a scan over contiguous pieces, as on one thread. Needs canonical roots (a group's root
 * is its smallest index), as the threaded local FOF gives; one thread otherwise. */
static size_t
_assign_halo_attr(FastPMFOFFinder * finder, PMGhostData * pgd, ptrdiff_t * head, size_t np, size_t np_ghosts, int nmin,
                  int nth)
{
    ptrdiff_t * offset = fastpm_memory_alloc(finder->p->mem, "FOFOffset", sizeof(offset[0]) * (np + np_ghosts), FASTPM_MEMORY_STACK);
    uint8_t * has_remote = fastpm_memory_alloc(finder->p->mem, "FOFHasRemote", sizeof(has_remote[0]) * (np + np_ghosts), FASTPM_MEMORY_STACK);
    uint8_t * has_local = fastpm_memory_alloc(finder->p->mem, "FOFHasLocal", sizeof(has_local[0]) * (np + np_ghosts), FASTPM_MEMORY_STACK);

    const ptrdiff_t n = np + np_ghosts;
    if(nth < 1) nth = 1;
    ptrdiff_t i;
#pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1)
    for(i = 0; i < n; i ++) {
        offset[i] = 0;
        has_remote[i] = 0;
        has_local[i] = 0;
    }

    /* set offset to number of particles in the halo */
#pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1)
    for(i = 0; i < n; i ++) {
#pragma omp atomic update
        offset[head[i]] ++;
    }

#pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1)
    for(i = 0; i < (ptrdiff_t) np; i ++) {
#pragma omp atomic write
        has_local[head[i]] = 1;
    }

    /* if the group is connected to a remote component */
    /* if the particle has a ghost, then */
    pm_ghosts_has_ghosts(pgd, has_remote);

    /* if connected to a particle that has ghost (only roots are written here, and a root's own flag needs no copy, so
     * the flags read are those of pm_ghosts_has_ghosts) */
#pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1)
    for(i = 0; i < (ptrdiff_t) np; i ++) {
        if(head[i] == i) continue;
        uint8_t r;
#pragma omp atomic read
        r = has_remote[i];
        if(r) {
#pragma omp atomic write
            has_remote[head[i]] = 1;
        }
    }

    /* if connected to a ghost */
#pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1)
    for(i = np; i < n; i ++) {
#pragma omp atomic write
        has_remote[head[i]] = 1;
    }

    /* assign attr index for groups at least contain 1 local particle: in index order, piece by piece */
    size_t * pc = calloc(nth + 1, sizeof(size_t));
    int t;
#pragma omp parallel for schedule(static, 1) num_threads(nth) if(nth > 1)
    for(t = 0; t < nth; t ++) {
        ptrdiff_t j;
        size_t c = 0;
        for(j = n * (int64_t) t / nth; j < n * (int64_t) (t + 1) / nth; j ++)
            if(head[j] == j && has_local[j] && (has_remote[j] || offset[j] >= nmin)) c ++;
        pc[t + 1] = c;
    }
    for(t = 0; t < nth; t ++) pc[t + 1] += pc[t];
#pragma omp parallel for schedule(static, 1) num_threads(nth) if(nth > 1)
    for(t = 0; t < nth; t ++) {
        ptrdiff_t j;
        size_t it = pc[t];
        for(j = n * (int64_t) t / nth; j < n * (int64_t) (t + 1) / nth; j ++) {
            /* only assign for the head */
            if(head[j] == j && has_local[j] && (has_remote[j] || offset[j] >= nmin)) {
                offset[j] = it;
                it ++;
            } else {
                offset[j] = -1;
            }
        }
    }

    size_t nhalos = pc[nth];
    free(pc);

    /* update head [i] to offset[head[i]], which stores the index in the halo store for this particle. */
    int bad = 0;
#pragma omp parallel for schedule(static) num_threads(nth) if(nth > 1) reduction(|:bad)
    for(i = 0; i < n; i ++) {
        head[i] = offset[head[i]];
        /* this will not happen if nmin == 1 */
        if(head[i] != -1 && head[i] > (ptrdiff_t) nhalos) bad = 1;
    }
    if(bad) fastpm_raise(-1, "head[i] > nhalos (%td) This shall not happen.\n", (ptrdiff_t) nhalos);

    fastpm_memory_free(finder->p->mem, has_local);
    fastpm_memory_free(finder->p->mem, has_remote);
    fastpm_memory_free(finder->p->mem, offset);

    return nhalos;
}
static double
periodic_add(double x, double wx, double y, double wy, double L)
{
    if(wx > 0) {
        while(y - x > L / 2) y -= L;
        while(y - x < -L / 2) y += L;

        return wx * x + wy * y;
    } else {
        return wy * y;
    }
}

/*
 * apply mask to a halo storage.
 * relable head, and halos->id
 * */
void
fastpm_fof_subsample_and_relabel(FastPMFOFFinder * finder,
    FastPMStore * halos,
    FastPMParticleMaskType * mask,
    ptrdiff_t * head)
{
    /* mapping goes from the old head[i] value to the new head[i] value */
    ptrdiff_t * mapping = fastpm_memory_alloc(finder->p->mem, "FOFMapping", sizeof(mapping[0]) * halos->np, FASTPM_MEMORY_STACK);

    ptrdiff_t i;
    for(i = 0; i < halos->np; i ++) {
        mapping[i] = -1;
        halos->id[i] = i;
    }

    /* remove non-contributing halo segments */
    fastpm_store_subsample(halos, mask, halos);

    for(i = 0; i < halos->np; i ++) {
        mapping[halos->id[i]] = i;
        halos->id[i] = i;
    }

    /* adjust head[i] */

    for(i = 0; i < finder->p->np; i ++) {
        if(head[i] >= 0) {
            head[i] = mapping[head[i]];
        }
    }

    fastpm_memory_free(finder->p->mem, mapping);
}

static void
fastpm_fof_apply_length_cut(FastPMFOFFinder * finder, FastPMStore * halos, ptrdiff_t * head)
{
    MPI_Comm comm = finder->priv->comm;

    FastPMParticleMaskType * mask = fastpm_memory_alloc(finder->p->mem, "LengthMask", sizeof(mask[0]) * halos->np, FASTPM_MEMORY_STACK);
    ptrdiff_t i;
    for(i = 0; i < halos->np; i ++) {
        /* remove halos that are shorter than nmin */
        if(halos->length[i] < finder->nmin) {
            mask[i] = 0;
        } else {
            mask[i] = 1;
        }
    }
    fastpm_fof_subsample_and_relabel(finder, halos, mask, head);
    fastpm_memory_free(finder->p->mem, mask);

    fastpm_info("After length cut we have %td halos (%td including ghost halos).\n", 
            fastpm_store_get_mask_sum(halos, comm),
            fastpm_store_get_np_total(halos, comm));
}

/* first every undecided halo; then the real halo with particles */
static int
FastPMLocalSortByMinID(const int i1,
                    const int i2,
                    FastPMStore * p)
{
    int v1 = (p->minid[i1] < p->minid[i2]);
    int v2 = (p->minid[i1] > p->minid[i2]);

    return v2 - v1;
}

static int
FastPMTargetMinID(FastPMStore * store, ptrdiff_t i, void * userdata)
{
    FastPMFOFFinder * finder = userdata;

    const uint32_t GOLDEN32 = 2654435761ul;
    /* const uint64_t GOLDEN64 = 11400714819323198549; */
    /* may over flow, but should be okay here as the periodicity is ggt NTask */
    int key = (store->minid[i] * GOLDEN32) % (unsigned) finder->priv->NTask;
    return key;
}

static int
FastPMTargetTask(FastPMStore * store, ptrdiff_t i, void * userdata)
{
    return store->task[i];
}

/* for debugging, move particles to a spatially unrelated rank */
static int
FastPMTargetFOF(FastPMStore * store, ptrdiff_t i, void * userdata)
{
#ifdef FASTPM_FOF_DEBUG
    PM * pm = userdata;
    int NTask;
    MPI_Comm_size(pm_comm(pm), &NTask);
    const uint32_t GOLDEN32 = 2654435761ul;
    /* const uint64_t GOLDEN64 = 11400714819323198549; */
    /* may over flow, but should be okay here as the periodicity is ggt NTask */
    int key = (store->id[i] * GOLDEN32) % (unsigned) NTask;
    return key;
#else
    return FastPMTargetPM(store, i, userdata);
#endif
}
/*
 * This function group halos by halos->minid[i].
 *
 * All halos with the same minid will have the same attribute values afterwards, except
 * a few book keeping items named in this function (see comments inside)
 *
 * */
static void
fastpm_fof_reduce_halo_attrs(FastPMFOFFinder * finder, FastPMStore * halos,
        void (* add_func) (FastPMFOFFinder * finder, FastPMStore * halo1, ptrdiff_t i1, FastPMStore * halo2, ptrdiff_t i2 ),
        void (* reduce_func)(FastPMFOFFinder * finder, FastPMStore * halo1, ptrdiff_t i1)
)
{

    ptrdiff_t i;

    ptrdiff_t first = -1;
    uint64_t lastminid = 0;

    /* ind is the array to use to replicate items */
    int * ind = fastpm_memory_alloc(finder->p->mem, "HaloPermutation", sizeof(ind[0]) * halos->np, FASTPM_MEMORY_STACK);

    /* the following items will have mask[i] == 1, but we will mark some to 0 if
     * they are not the principle (first) halos segment with this minid */
    for(i = 0; i < halos->np + 1; i++) {
        /* we use i == halos->np to terminate the last segment */
        if(first == -1 || i == halos->np || lastminid != halos->minid[i]) {
            if (first >= 0) {
                /* a segment ended */
                ptrdiff_t j;
                for(j = first; j < i; j ++) {
                    ind[j] = first;
                }
            }
            if (i < halos->np) {
                /* a segment started */
                halos->mask[i] = 1;
                lastminid = halos->minid[i];
            }
            /* starting a segment of the same halos */
            first = i;
        } else {
            /* inside segment, simply add the ith halo to the first of the segment */
            halos->mask[i] = 0;
            add_func(finder, halos, first, halos, i);
        }
    }

    /* use permute to replicate the first halo attr to the rest:
     *
     * we do not want to replicate
     * - fof, as fof.task is the original mpi rank of the halo
     * - id, as it is the original location of the halo on the original mpi rank. 
     * - mask, whether it is primary or not
     *
     * we need to replicate because otherwise when we return the head array on the
     * original ranks will be violated.
     *   */

    FastPMStore save[1];

    /* FIXME: add a method for this! */
    memcpy(save->columns, halos->columns, sizeof(save->columns));

    halos->minid = NULL;
    halos->task = NULL;
    halos->id = NULL;
    halos->mask = NULL;

    fastpm_store_permute(halos, ind);

    memcpy(halos->columns, save->columns, sizeof(save->columns));

    for(i = 0; i < halos->np; i++) {
        reduce_func(finder, halos, i);
    }

    fastpm_memory_free(finder->p->mem, ind);
}


/* The convert and add functions of the halo attributes below read from the one-row store h1 only the columns that
 * convert sets, x and v (the halo's centre and velocity, for the extended attributes) and q (kept when the particles
 * have none). For these two pairs only x, v and q of the halo are copied into h1, not its whole row: the same values,
 * at a fraction of the cost (two whole-row copies for each particle in a halo were most of the time after the merge,
 * ~12 s an output at 2048^3). */
static void _convert_basic_halo_attrs(FastPMFOFFinder * finder, FastPMStore * p, ptrdiff_t i, FastPMStore * halos);
static void _convert_extended_halo_attrs(FastPMFOFFinder * finder, FastPMStore * p, ptrdiff_t i, FastPMStore * halos);

static inline void
_take_halo_xvq(FastPMStore * halos, ptrdiff_t hid, FastPMStore * h1)
{
    int d;
    for(d = 0; d < 3; d ++) {
        if(halos->x) h1->x[0][d] = halos->x[hid][d];
        if(halos->v) h1->v[0][d] = halos->v[hid][d];
        if(halos->q) h1->q[0][d] = halos->q[hid][d];
    }
}

static double fof_attr_loop_time = 0;   /* the particle loop of the last fastpm_fof_compute_halo_attrs (the rest's timers) */

/* ranges [cut[t], cut[t + 1]) of halo indices with about equal numbers of particles (c: particles per halo, tot their
 * sum), for the particle loop of fastpm_fof_compute_halo_attrs on nth threads */
static ptrdiff_t *
_attr_ranges(const int64_t * c, ptrdiff_t nh, int64_t tot, int nth)
{
    ptrdiff_t * cut = malloc(sizeof(ptrdiff_t) * (nth + 1));
    ptrdiff_t i;
    int t = 1;
    int64_t acc = 0;
    cut[0] = 0;
    for(i = 0; i < nh && t < nth; i ++) {
        acc += c[i];
        while(t < nth && acc * nth >= (int64_t) t * tot) cut[t ++] = i + 1;
    }
    while(t <= nth) cut[t ++] = nh;
    return cut;
}

static void
fastpm_fof_compute_halo_attrs(FastPMFOFFinder * finder, FastPMStore * halos,
            ptrdiff_t * head,
            void (*convert_func)(FastPMFOFFinder * finder, FastPMStore * p, ptrdiff_t i, FastPMStore * halos),
            void (*add_func)(FastPMFOFFinder * finder, FastPMStore * halos, ptrdiff_t i1, FastPMStore * halos2, ptrdiff_t i2),
            void (*reduce_func)(FastPMFOFFinder * finder, FastPMStore * halos, ptrdiff_t i)
)
{
    MPI_Comm comm = finder->priv->comm;

    ptrdiff_t i;
    int xvq = convert_func == _convert_basic_halo_attrs || convert_func == _convert_extended_halo_attrs;
    double tloop = MPI_Wtime();

    /* the particle loop on threads (FOF threads, halo_otf_fof_cores: the rank's share by its particles in halos), each
     * on a range of halos and over all particles in order, so that every halo adds its particles in the order of the
     * loop on one thread: the same bits. FASTPM_FOF_ATTR_THREADS = n (checks): n threads on every rank. */
    int nth = 1;
    int64_t * cnt = NULL, tot = 0;
    const char * fe = getenv("FASTPM_FOF_ATTR_THREADS");
    if(xvq && (finder->nthreads != 0 || (fe && atoi(fe) > 0))) {
        cnt = calloc(halos->np + 1, sizeof(int64_t));
        for(i = 0; i < finder->p->np; i ++) {
            ptrdiff_t hid = head[i];
            if(hid < 0) continue;
            if(hid >= halos->np) {
                fastpm_raise(-1, "halo of a particle out of bounds (%td > %td)\n", hid, halos->np);
            }
            cnt[hid] ++;
            tot ++;
        }
        nth = fe && atoi(fe) > 0 ? atoi(fe) : fastpm_fof_thread_count(finder->nthreads, (double) tot, comm);
    }
    if(nth > 1 && tot > 0) {
        ptrdiff_t * cut = _attr_ranges(cnt, halos->np, tot, nth);
        FastPMStore * hs = malloc(sizeof(FastPMStore) * nth);
        int t;
        for(t = 0; t < nth; t ++) {
            fastpm_store_init(&hs[t], "FOF", 1, halos->attributes, FASTPM_MEMORY_HEAP);
            hs[t].np = 1;
            hs[t].meta = halos->meta;
        }
#pragma omp parallel num_threads(nth)
        {
            int t0 = 0, tn = 1, tr;
#ifdef _OPENMP
            t0 = omp_get_thread_num();
            tn = omp_get_num_threads();
#endif
            for(tr = t0; tr < nth; tr += tn) {   /* every range, also with a smaller team */
                ptrdiff_t a = cut[tr], b = cut[tr + 1], j;
                FastPMStore * h = &hs[tr];
                if(a == b) continue;
                for(j = 0; j < finder->p->np; j ++) {
                    ptrdiff_t hid = head[j];
                    if(hid < a || hid >= b) continue;
                    _take_halo_xvq(halos, hid, h);
                    convert_func(finder, finder->p, j, h);
                    add_func(finder, halos, hid, h, 0);
                }
            }
        }
        for(t = nth - 1; t >= 0; t --) fastpm_store_destroy(&hs[t]);   /* the pool's heap: last in, first out */
        free(hs);
        free(cut);
    } else {
    FastPMStore h1[1];
    fastpm_store_init(h1, "FOF", 1, halos->attributes, FASTPM_MEMORY_HEAP);
    if(xvq) {
        h1->np = 1;
        h1->meta = halos->meta;
    }

    for(i = 0; i < finder->p->np; i++) {
        ptrdiff_t hid = head[i];
        if(hid < 0) continue;


        if(hid >= halos->np) {
            fastpm_raise(-1, "halo of a particle out of bounds (%td > %td)\n", hid, halos->np);
        }

        /* initialize h1 with existing halo attributes for this particle */
        if(xvq) _take_halo_xvq(halos, hid, h1);
        else fastpm_store_take(halos, hid, h1, 0);

        convert_func(finder, finder->p, i, h1);

        add_func(finder, halos, hid, h1, 0);
    }

    fastpm_store_destroy(h1);
    }
    free(cnt);
    fof_attr_loop_time = MPI_Wtime() - tloop;
    /* decompose halos by minid (gather); if all halo segments of the same minid are on the same rank, we can combine
     * these into a single entry, then replicate for each particle to look up;
     * halo segments that have no local particles are never exchanged to another rank. */
    if(0 != fastpm_store_decompose(halos,
            (fastpm_store_target_func) FastPMTargetMinID, finder, comm)) {

        fastpm_raise(-1, "out of space sending halos by MinID.\n");
    }

    /* now head[i] is no longer the halo attribute of particle i. */

    /* to combine, first local sort by minid; those without local particles are moved to the beginning
     * so we can easily skip them. */
    fastpm_store_sort(halos, FastPMLocalSortByMinID);

    /* reduce and update properties */
    fastpm_fof_reduce_halo_attrs(finder, halos, add_func, reduce_func);

    /* decompose halos by task (return) */
    if (0 != fastpm_store_decompose(halos,
            (fastpm_store_target_func) FastPMTargetTask, finder, comm)) {
        fastpm_raise(-1, "out of space for gathering halos this shall never happen.\n");
    }
    /* local sort by id (restore the order) */
    fastpm_store_sort(halos, FastPMLocalSortByID);

    /* now head[i] is again the halo attribute of particle i. */
}

/*
 * compute the attrs of the local halo segments based on local particles.
 * head : the hid of each particle; 
 * fofsave : the minid of each particle (unique label of each halo)
 *
 * if a halo has no local particles,  halos->mask[i] is set to 0.
 * if a halo has any local particles, and halos->mask[i] is set to 1.
 * */
static void
fastpm_fof_remove_empty_halos(FastPMFOFFinder * finder, FastPMStore * halos, uint64_t * minid, ptrdiff_t * head)
{

    /* */
    ptrdiff_t i;

    /* set minid and task of the halo; all of the halo particles of the same minid needs to be reduced */
    for(i = 0; i < finder->p->np; i++) {
        /* set the minid of the halo; need to take care of the ghosts too.
         * even though we do not add them to the attributes */
        ptrdiff_t hid = head[i];

        if(hid < 0) continue;

        if(halos->mask[hid] == 0) {
            /* halo will be reduced by minid */
            halos->minid[hid] = minid[i];
            halos->mask[hid] = 1;
        } else {
            if(halos->minid[hid] != minid[i]) {
                fastpm_raise(-1, "Consistency check failed after FOF global merge.\n");
            }
        }
    }

    /* halo will be returned to this task;
     * we save ThisTask here.*/
    for(i = 0; i < halos->np; i ++) {
        halos->task[i] = finder->priv->ThisTask;
    }

    fastpm_fof_subsample_and_relabel(finder, halos, halos->mask, head);
}

static void
_add_basic_halo_attrs(FastPMFOFFinder * finder, FastPMStore * halos, ptrdiff_t hid, FastPMStore * h1, ptrdiff_t i)
{
    double * boxsize = finder->priv->boxsize;

    if(halos->aemit)
        halos->aemit[hid] += h1->aemit[i];

    int d;

    for(d = 0; d < 3; d++) {
        if(halos->v)
            halos->v[hid][d] += h1->v[i][d];
        if(halos->dx1)
            halos->dx1[hid][d] += h1->dx1[i][d];
        if(halos->dx2)
            halos->dx2[hid][d] += h1->dx2[i][d];
    }

    if(halos->x) {
        for(d = 0; d < 3; d++) {
            if(boxsize) {
                halos->x[hid][d] = periodic_add(
                    halos->x[hid][d] / halos->length[hid], halos->length[hid],
                    h1->x[i][d] / h1->length[i], h1->length[i], boxsize[d]);
            } else {
                halos->x[hid][d] += h1->x[i][d];
            }
        }
    }

    if(halos->q) {
        for(d = 0; d < 3; d ++) {
            if (boxsize) {
                halos->q[hid][d] = periodic_add(
                    halos->q[hid][d] / halos->length[hid], halos->length[hid],
                    h1->q[i][d] / h1->length[i], h1->length[i], boxsize[d]);
            } else {
                halos->q[hid][d] += h1->q[i][d];
            }
        }
    }
    /* do this after the loop because x depends on the old length. */
    halos->length[hid] += h1->length[i];
}

/* convert a particle to the first halo in the halo store */
static void
_convert_basic_halo_attrs(FastPMFOFFinder * finder, FastPMStore * p, ptrdiff_t i, FastPMStore * halos)
{
    int hid = 0;

    int d;

    double q[3];

    if(halos->q && fastpm_store_has_q(p)) {
        fastpm_store_get_q_from_id(p, p->id[i], q);
    }
    halos->length[hid] = 1;

    for(d = 0; d < 3; d++) {
        if(halos->x)
            halos->x[hid][d] = p->x[i][d];
        if(halos->v)
            halos->v[hid][d] = p->v[i][d];
        if(halos->dx1)
            halos->dx1[hid][d] = p->dx1[i][d];
        if(halos->dx2)
            halos->dx2[hid][d] = p->dx2[i][d];
        if(halos->q && fastpm_store_has_q(p)) {
            halos->q[hid][d] = q[d];
        }
    }

    if(halos->aemit)
        halos->aemit[hid] = p->aemit[i];
}
static void
_reduce_basic_halo_attrs(FastPMFOFFinder * finder, FastPMStore * halos, ptrdiff_t i)
{
    int d;
    double n = halos->length[i];

    for(d = 0; d < 3; d++) {
        if(halos->x)
            halos->x[i][d] /= n;
        if(halos->v)
            halos->v[i][d] /= n;
        if(halos->dx1)
            halos->dx1[i][d] /= n;
        if(halos->dx2)
            halos->dx2[i][d] /= n;
        if(halos->q)
            halos->q[i][d] /= n;
    }
    if(halos->aemit)
        halos->aemit[i] /= n;
}

static void
_add_extended_halo_attrs(FastPMFOFFinder * finder, FastPMStore * h1, ptrdiff_t i1, FastPMStore * h2, ptrdiff_t i2)
{
    int d;
    if(h1->rvdisp) {
        for(d = 0; d < 9; d ++) {
            h1->rvdisp[i1][d] += h2->rvdisp[i2][d];
        }
    }
    if(h1->vdisp) {
        for(d = 0; d < 6; d ++) {
            h1->vdisp[i1][d] += h2->vdisp[i2][d];
        }
    }
    if(h1->rdisp) {
        for(d = 0; d < 6; d ++) {
            h1->rdisp[i1][d] += h2->rdisp[i2][d];
        }
    }
}

static void
_convert_extended_halo_attrs(FastPMFOFFinder * finder, FastPMStore * p, ptrdiff_t i, FastPMStore * halos)
{
    int hid = 0;

    int d;
    double rrel[3];

    for(d = 0; d < 3; d ++) {
        rrel[d] = p->x[i][d] - halos->x[hid][d];

        if(finder->priv->boxsize) {
            double L = finder->priv->boxsize[d];
            while(rrel[d] > L / 2) rrel[d] -= L;
            while(rrel[d] < -L / 2) rrel[d] += L;
        }
    }

    if(halos->vdisp) {
        /* FIXME: add hubble expansion term based on aemit and hubble function? needs to modify Finder object */

        double vrel[3];
        for(d = 0; d < 3; d ++) {
            vrel[d] = p->v[i][d] - halos->v[hid][d];
        }
        for(d = 0; d < 3; d ++) {
            halos->vdisp[hid][d] = vrel[d] * vrel[d];
            halos->vdisp[hid][d + 3] = vrel[d] * vrel[(d + 1) % 3];
        }
    }
    if(halos->rvdisp) {
        /* FIXME: add hubble expansion term based on aemit and hubble function? needs to modify Finder object */

        double vrel[3];
        for(d = 0; d < 3; d ++) {
            vrel[d] = p->v[i][d] - halos->v[hid][d];
        }
        for(d = 0; d < 3; d ++) {
            halos->rvdisp[hid][d] = rrel[d] * vrel[d];
            halos->rvdisp[hid][d + 3] = rrel[d] * vrel[(d + 1) % 3];
            halos->rvdisp[hid][d + 6] = rrel[d] * vrel[(d + 2) % 3];
        }
    }
    if(halos->rdisp) {
        for(d = 0; d < 3; d ++) {
            halos->rdisp[hid][d] = rrel[d] * rrel[d];
            halos->rdisp[hid][d + 3] = rrel[d] * rrel[(d + 1) % 3];
        }
    }
}
static void
_reduce_extended_halo_attrs(FastPMFOFFinder * finder, FastPMStore * halos, ptrdiff_t hid)
{
    double n = halos->length[hid];
    int d;
    if(halos->rvdisp) {
        for(d = 0; d < 9; d ++) {
            halos->rvdisp[hid][d] /= n;
        }
    }
    if(halos->vdisp) {
        for(d = 0; d < 6; d ++) {
            halos->vdisp[hid][d] /= n;
        }
    }
    if(halos->rdisp) {
        for(d = 0; d < 3; d ++) {
            halos->rdisp[hid][d] /= n;
        }
    }
}

/* This function creates the storage object for halo segments that are local on this
 * rank. We store many attributes. We only allow a flucutation of 2 around avg_halos.
 * this should be OK, since we will only redistribute by the MinID, which are supposed
 * to be very uniform.
 * */
void
fastpm_fof_allocate_halos(FastPMStore * halos,
    size_t nhalos,
    FastPMStore * p,
    int include_q,
    MPI_Comm comm)
{

    FastPMColumnTags attributes = p->attributes;
    attributes |= COLUMN_MASK;
    attributes |= COLUMN_LENGTH | COLUMN_MINID | COLUMN_TASK;
    attributes |= COLUMN_RDISP | COLUMN_VDISP | COLUMN_RVDISP;
    if(!(p->attributes & COLUMN_VEL)) attributes &= ~(COLUMN_VDISP | COLUMN_RVDISP);   /* a store without velocities */
    attributes |= COLUMN_ACC; /* ACC used as the first particle position offset */
    attributes &= ~COLUMN_POTENTIAL;
    attributes &= ~COLUMN_DENSITY;
    attributes &= ~COLUMN_TIDAL;

    /* store initial position only for periodic case. non-periodic suggests light cone and
     * we cannot infer q from ID sensibly. (crashes there) */
    if(include_q) {
        attributes |= COLUMN_Q;
    } else {
        attributes &= ~COLUMN_Q;
    }

    double avg_halos;
    double max_halos;
    /* + 1 to ensure avg_halos > 0 */
    MPIU_stats(comm, nhalos + 1, "->", &avg_halos, &max_halos);

    fastpm_info("Allocating %d halos per rank for final catalog.\n", (size_t) max_halos * 2);

    /* give it enough space for rebalancing. */
    fastpm_store_init(halos, NULL, (size_t) (max_halos * 2),
            attributes,
            FASTPM_MEMORY_FLOATING);

    halos->np = nhalos;
    halos->meta = p->meta;

    ptrdiff_t i;
    for(i = 0; i < halos->np; i++) {
        halos->id[i] = i;

        halos->mask[i] = 0; /* unselect the halos ; will turn this only if any particle is used */
        /* everthing should have been set to zero already by fastpm_store_init */
    }
}

/* the slab axis of fof_slabs.c: the longest side of this rank's domain (the axis the mesh does not split) */
static int
_fof_slab_axis(PM * pm)
{
    PMRegion * r = pm_i_region(pm);
    ptrdiff_t * nm = pm_nmesh(pm);
    double * bs = pm_boxsize(pm);
    int d, best = 2;
    for(d = 1; d >= 0; d --)
        if(r->size[d] * bs[d] / nm[d] > r->size[best] * bs[best] / nm[best]) best = d;
    return best;
}

ptrdiff_t *
fastpm_fof_execute(FastPMFOFFinder * finder,
    double linkinglength,
    FastPMStore * halos,
    FastPMParticleMaskType * active)
{
    /* initial decompose -- reduce number of ghosts */
    FastPMStore * p = finder->p;
    PMGhostData * pgd = finder->priv->pgd;
    size_t np_and_ghosts = p->np + pgd->p->np;
    ptrdiff_t * head = fastpm_memory_alloc(p->mem, "FOFHead",
                    sizeof(head[0]) * np_and_ghosts, FASTPM_MEMORY_STACK);


    FastPMParticleMaskType * old_mask = finder->p->mask;
    int use_mask;

    if(active) {
        finder->p->mask = active;
        pm_ghosts_send(pgd, COLUMN_MASK);
        use_mask = 1;
    } else {
        use_mask = 0;
    }

    FastPMStore * stores[2] = {p, pgd->p};

    /* timers of this call (tree, local FOF, merge across ranks, the rest), logged as max and mean over ranks */
    double tt[5];
    tt[0] = MPI_Wtime();
    /* nthreads != 0: the local FOF on threads (fof_slabs.c), group roots made canonical */
    int threaded = finder->nthreads != 0;
    finder->priv->root = _create_kdtree(&finder->priv->tree,
                                        finder->kdtree_thresh,
                                        stores, 2, finder->priv->boxsize, use_mask, !threaded);

    ptrdiff_t i;
    /* kdcount will only modify the head of active particles.
     * thus inactive particles are never linked. */
    for(i = 0; i < np_and_ghosts; i ++) {
        head[i] = i;
    }
    /* local find of p and the ghosts */
    tt[1] = MPI_Wtime();
    double ntree = (double) finder->priv->tree.ind_size;   /* the particles linked (active ones only, with a mask) */
    FastPMFOFSlabStats sst = {.threads = 1, .slabs = 1};
    int nth = 1;   /* the rank's FOF threads (also for the halo assignment below) */
    if(threaded) {
        nth = fastpm_fof_share_threads(finder->nthreads, linkinglength, ntree, finder->priv->comm);
        fastpm_fof_slabs(&finder->priv->tree, linkinglength, head, nth, _fof_slab_axis(finder->pm), &sst);
        fastpm_fof_share_record(linkinglength, ntree, &sst);
        double tcr = MPI_Wtime();
        fastpm_fof_canonical_roots_threads(head, np_and_ghosts, nth);
        sst.troots = MPI_Wtime() - tcr;
    } else {
        kd_fof(finder->priv->root, linkinglength, head);
    }
    tt[2] = MPI_Wtime();

    /* nothing below uses the tree: free it (index 8 bytes per particle and the nodes, 112 bytes each) before the
     * merge allocates its own per-particle arrays, so the two never add up (stack order: the tree is on top) */
    _free_kdtree(&finder->priv->tree, finder->priv->root);
    finder->priv->root = NULL;

    FastPMStore savebuff[1];
    fastpm_store_init(savebuff, p->name, np_and_ghosts, COLUMN_MINID, FASTPM_MEMORY_STACK);

    _fof_global_merge (finder, p, pgd, savebuff->minid, head, threaded ? nth : 1);
    tt[3] = MPI_Wtime();
    double tr[6];   /* the rest: assign, empty halos, basic attributes (their particle loop), length cut, extended (loop) */

    /* assign halo attr entries. This will keep only candidates that can possibly reach to nmin */
    size_t nsegments = _assign_halo_attr(finder, pgd, head, p->np, pgd->p->np, finder->nmin, nth);

    fastpm_info("Found %td halos segments >= %d particles; or cross linked. \n", nsegments, finder->nmin);
    /* create local halos */
    fastpm_fof_allocate_halos(halos, nsegments, finder->p, finder->priv->boxsize != NULL, finder->priv->comm);
    tr[0] = MPI_Wtime();
    /* remove halos without any local particles */
    fastpm_fof_remove_empty_halos(finder, halos, savebuff->minid, head);

    fastpm_store_destroy(savebuff);
    tr[1] = MPI_Wtime();

    /* reduce the primary halo attrs */
    fastpm_fof_compute_halo_attrs(finder, halos, head, _convert_basic_halo_attrs, _add_basic_halo_attrs, _reduce_basic_halo_attrs);
    tr[2] = MPI_Wtime();
    tr[3] = fof_attr_loop_time;

    #ifdef FASTPM_FOF_DEBUG
    {
        int i;
        for(i  = 0; i < halos->np; i ++) {
            fastpm_ilog(INFO, "Task = %d, Halo[%d] = %d mask=%d MINID=%ld\n", finder->priv->ThisTask, i, halos->length[i], halos->mask[i], halos->minid[i]);
        }
    }
    #endif

    /* apply length cut */
    fastpm_fof_apply_length_cut(finder, halos, head);
    tr[4] = MPI_Wtime();

    /* reduce the primary halo attrs */
    fastpm_fof_compute_halo_attrs(finder, halos, head, _convert_extended_halo_attrs, _add_extended_halo_attrs, _reduce_extended_halo_attrs);
    tr[5] = fof_attr_loop_time;

    /* restore mask */
    finder->p->mask = old_mask;

    tt[4] = MPI_Wtime();
    {
        double v[5] = {tt[1] - tt[0], tt[2] - tt[1], tt[3] - tt[2], tt[4] - tt[3], ntree};
        double mx[5], sm[5];
        MPI_Allreduce(v, mx, 5, MPI_DOUBLE, MPI_MAX, finder->priv->comm);
        MPI_Allreduce(v, sm, 5, MPI_DOUBLE, MPI_SUM, finder->priv->comm);
        int nt = finder->priv->NTask;
        fastpm_info("FOF timers (s, max/mean over ranks): tree %.2f/%.2f local %.2f/%.2f merge %.2f/%.2f rest %.2f/%.2f; "
                    "particles in the tree (with ghosts) %.4g/%.4g\n", mx[0], sm[0] / nt, mx[1], sm[1] / nt, mx[2], sm[2] / nt,
                    mx[3], sm[3] / nt, mx[4], sm[4] / nt);
        double r[7] = {tr[0] - tt[3], tr[1] - tr[0], tr[2] - tr[1], tr[3], tr[4] - tr[2], tt[4] - tr[4], tr[5]}, rx[7], rs[7];
        MPI_Allreduce(r, rx, 7, MPI_DOUBLE, MPI_MAX, finder->priv->comm);
        MPI_Allreduce(r, rs, 7, MPI_DOUBLE, MPI_SUM, finder->priv->comm);
        fastpm_info("FOF rest (s, max/mean over ranks): assign %.2f/%.2f empty %.2f/%.2f basic %.2f/%.2f (particle loop "
                    "%.2f/%.2f) cut %.2f/%.2f extended %.2f/%.2f (particle loop %.2f/%.2f)\n", rx[0], rs[0] / nt, rx[1],
                    rs[1] / nt, rx[2], rs[2] / nt, rx[3], rs[3] / nt, rx[4], rs[4] / nt, rx[5], rs[5] / nt, rx[6], rs[6] / nt);
        if(threaded) {
            double u[10] = {sst.threads, sst.slabs, ntree > 0 ? sst.nboundary / ntree : 0, sst.tsort, sst.tslabs, sst.tstitch,
                           sst.tslabmax, sst.tslabsum, sst.tlayermax, sst.troots};
            double ux[10], us[10];
            MPI_Allreduce(u, ux, 10, MPI_DOUBLE, MPI_MAX, finder->priv->comm);
            MPI_Allreduce(u, us, 10, MPI_DOUBLE, MPI_SUM, finder->priv->comm);
            fastpm_info("FOF threads (max/mean over ranks): threads %g/%.2f slabs %g/%.1f boundary fraction %.4f/%.4f; "
                        "s: sort %.2f/%.2f slabs %.2f/%.2f stitch %.2f/%.2f maxslab %.2f/%.2f slabsum %.2f/%.2f "
                        "maxlayer %.2f/%.2f roots %.2f/%.2f\n", ux[0], us[0] / nt, ux[1], us[1] / nt,
                        ux[2], us[2] / nt, ux[3], us[3] / nt, ux[4], us[4] / nt, ux[5], us[5] / nt, ux[6], us[6] / nt,
                        ux[7], us[7] / nt, ux[8], us[8] / nt, ux[9], us[9] / nt);
        }
    }

    /* halos stores halos that spans to this rank, with duplication.
     * only those where mask==1 are primary
     * the others are ghosts with the correct properties but shall not show up in the
     * catalog.
     *
     * halos[head[i]] is the hosting halo of particle i, if head[i] >= 0.
     * */
    return head;
}

void
fastpm_fof_destroy(FastPMFOFFinder * finder)
{
    pm_ghosts_free(finder->priv->pgd);
    free(finder->priv);
}


