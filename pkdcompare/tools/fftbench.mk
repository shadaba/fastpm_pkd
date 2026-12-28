# build fftbench in a FastPM build tree, after make:  make -C <tree>/tests -f <this dir>/fftbench.mk FFTBENCH_SRC=<this dir>/fftbench.c
include ../Makefile.local
include ../Makefile.rules
CPPFLAGS += -I../api/ -I../lua/ -I../depends/install/include
fftbench: $(FFTBENCH_SRC) ../libfastpm/libfastpm.a ../depends/libfastpm-dep.a
	$(CC) $(CPPFLAGS) $(OPTIMIZE) $(OPENMP) -o $@ $(FFTBENCH_SRC) ../libfastpm/libfastpm.a ../depends/libfastpm-dep.a \
	    $(LDFLAGS) $(GSL_LIBS) -lm
