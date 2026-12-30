FASTPM_BEGIN_DECLS

typedef enum { FASTPM_PAINTER_CIC, FASTPM_PAINTER_LINEAR, FASTPM_PAINTER_QUAD, FASTPM_PAINTER_LANCZOS} FastPMPainterType;

struct FastPMPainter {
    PM * pm;

    void   (*paint)(FastPMPainter * painter, FastPMFloat * canvas, double pos[3], double weight, int diffdir);
    double (*readout)(FastPMPainter * painter, FastPMFloat * canvas, double pos[3], int diffdir);
    fastpm_kernelfunc kernel;
    fastpm_kernelfunc diff;

    int diffdir;
    int support;
    double hsupport;
    double invh;
    int left; /* offset to start the kernel, (support - 1) / 2*/
    int Npoints; /* (support) ** 3 */
    double shift;
};

void fastpm_painter_init(FastPMPainter * painter, PM * pm,
        FastPMPainterType type, int support);

void
fastpm_paint_local(FastPMPainter * painter, FastPMFloat * canvas,
        FastPMStore * p, size_t size, FastPMFieldDescr field);

void
fastpm_readout_local_grad4(FastPMPainter * painter, FastPMFloat * canvas,
    FastPMStore * p, size_t size, FastPMFieldDescr field, int dir);

/* Ghost support needed by fastpm_readout_local_grad4 (painting support + 4). */
int fastpm_painter_grad4_support(FastPMPainter * painter);

/* The force's readout in one pass: the three gradient components (as fastpm_readout_local_grad4) into acc and the
 * CIC value into potential if the store has it, the same bits as the four passes. CIC painter only
 * (fastpm_painter_has_grad4_all). On nthreads threads (0: the default team); every particle's values are its own,
 * so they do not depend on the threads. */
int fastpm_painter_has_grad4_all(FastPMPainter * painter);
void
fastpm_readout_local_grad4_all(FastPMPainter * painter, FastPMFloat * canvas, FastPMStore * p, size_t size, int nthreads);

void
fastpm_readout_local(FastPMPainter * painter, FastPMFloat * canvas,
        FastPMStore * p, size_t size, FastPMFieldDescr field);

void
fastpm_paint(FastPMPainter * painter, FastPMFloat * canvas,
        FastPMStore * p, FastPMFieldDescr field);

FASTPM_END_DECLS
