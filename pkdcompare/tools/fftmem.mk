# build fftmem in a FastPM build tree, after make:  make -C <tree>/tests -f <this dir>/fftmem.mk FFTMEM_SRC=<this dir>/fftmem.c
include ../Makefile.local
include ../Makefile.rules
CPPFLAGS += -I../api/ -I../lua/ -I../depends/install/include
fftmem: $(FFTMEM_SRC) ../libfastpm/libfastpm.a ../depends/libfastpm-dep.a
	$(CC) $(CPPFLAGS) $(OPTIMIZE) $(OPENMP) -o $@ $(FFTMEM_SRC) ../libfastpm/libfastpm.a ../depends/libfastpm-dep.a \
	    $(LDFLAGS) $(GSL_LIBS) -lm
