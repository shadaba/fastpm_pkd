/* Write bandwidth of the ways a FastPM halo table could be written: every rank writes its block of one shared file
 * (MPI-IO independent write_at as halo_otf.c's write_table; POSIX pwrite at the same offsets, all at once or one
 * rank at a time in rank order: ring), or one file per rank.
 *   mpirun -np N iobench <dir> <MB per rank> <mode: mpiio|pwrite|ring|own> [repeats]
 * Prints the time from the first barrier to the last (open, write, close) and the aggregate rate. */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>

int main(int argc, char ** argv)
{
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    const char * dir = argv[1];
    size_t B = (size_t) (atof(argv[2]) * 1048576);
    const char * mode = argv[3];
    int reps = argc > 4 ? atoi(argv[4]) : 3;
    char * buf = malloc(B);
    size_t i;
    for(i = 0; i < B; i ++) buf[i] = (char) (i * 7 + rank);
    char path[4096];
    int r;
    for(r = 0; r < reps; r ++) {
        if(!strcmp(mode, "own")) snprintf(path, sizeof path, "%s/io_%s_%d_%d", dir, mode, r, rank);
        else snprintf(path, sizeof path, "%s/io_%s_%d", dir, mode, r);
        MPI_Barrier(MPI_COMM_WORLD);
        double t0 = MPI_Wtime();
        MPI_Offset off = (MPI_Offset) rank * B;
        if(!strcmp(mode, "mpiio")) {
            MPI_File fh;
            MPI_File_open(MPI_COMM_WORLD, path, MPI_MODE_CREATE | MPI_MODE_WRONLY, MPI_INFO_NULL, &fh);
            MPI_File_set_size(fh, 0);
            size_t done = 0;
            while(done < B) {
                size_t chunk = B - done > (1L << 30) ? (1L << 30) : B - done;
                MPI_File_write_at(fh, off + done, buf + done, (int) chunk, MPI_BYTE, MPI_STATUS_IGNORE);
                done += chunk;
            }
            MPI_File_close(&fh);
        } else if(!strcmp(mode, "pwrite")) {
            if(rank == 0) { int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0644); close(fd); }
            MPI_Barrier(MPI_COMM_WORLD);
            int fd = open(path, O_WRONLY);
            size_t done = 0;
            while(done < B) { ssize_t w = pwrite(fd, buf + done, B - done, off + done); if(w <= 0) break; done += w; }
            close(fd);
        } else if(!strcmp(mode, "ring")) {   /* one writer at a time, in rank order (a token) */
            if(rank == 0) { int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0644); close(fd); }
            MPI_Barrier(MPI_COMM_WORLD);
            int tok = 0;
            if(rank > 0) MPI_Recv(&tok, 1, MPI_INT, rank - 1, 7, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            int fd = open(path, O_WRONLY);
            size_t done = 0;
            while(done < B) { ssize_t w = pwrite(fd, buf + done, B - done, off + done); if(w <= 0) break; done += w; }
            close(fd);
            if(rank < size - 1) MPI_Send(&tok, 1, MPI_INT, rank + 1, 7, MPI_COMM_WORLD);
        } else {
            int fd = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0644);
            size_t done = 0;
            while(done < B) { ssize_t w = write(fd, buf + done, B - done); if(w <= 0) break; done += w; }
            close(fd);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        double t1 = MPI_Wtime();
        if(rank == 0) printf("%-6s %3d ranks x %7.1f MB: %6.2f s, %6.2f GB/s\n", mode, size, B / 1048576.0, t1 - t0,
                             (double) B * size / (t1 - t0) / 1e9);
        fflush(stdout);
        MPI_Barrier(MPI_COMM_WORLD);
        if(!strcmp(mode, "own") || rank == 0) unlink(path);
        MPI_Barrier(MPI_COMM_WORLD);
    }
    free(buf);
    MPI_Finalize();
    return 0;
}
