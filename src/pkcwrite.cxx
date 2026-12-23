// FastPM -> pkdgrav3 snapcomp (.pkc) writer. See pkcwrite.h.
#include "pkcwrite.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "snapcomp/snapcomp.h"

extern "C" void fastpm_pkc_suffix(double percent, char* buf, size_t len) {
    if (std::fabs(percent - std::round(percent)) < 1e-9) {
        std::snprintf(buf, len, ".s%02d", int(std::lround(percent)));   // pkdgrav3's names (s01, s25)
        return;
    }
    char num[32];
    std::snprintf(num, sizeof num, "%.6g", percent);                    // 0.1 -> "0.1"
    for (char* c = num; *c; ++c)
        if (*c == '.') *c = 'p';                                        // -> "0p1"
    std::snprintf(buf, len, ".s%s", num);
}

namespace {
std::string file_name(const char* prefix, double percent, int rank) {
    char sfx[32], suffix[64];
    fastpm_pkc_suffix(percent, sfx, sizeof sfx);
    std::snprintf(suffix, sizeof suffix, "%s.%d.pkc", sfx, rank);
    return std::string(prefix) + suffix;
}
} // namespace

extern "C" int fastpm_pkc_write(const FastPMPkcParams* par, int rank, int nranks, size_t np, const void* xv, int x_is_float,
                                const float (*v)[3], const uint64_t* id, const float* pot, FastPMPkcStats* stats, char* errbuf,
                                size_t errlen) {
    using clock = std::chrono::steady_clock;
    auto t0 = clock::now();
    FastPMPkcStats st;
    std::memset(&st, 0, sizeof st);
    try {
        snapcomp::Header h;
        h.n_total = par->n_total;
        h.lattice_n = par->lattice_n;
        snapcomp::choose_grid(par->boxsize * 1000.0, par->pos_step_kpch, par->n_total, h.ncell, h.sub);
        h.vel_step = par->vel_step_kms;
        // writer unit -> km/s: pkdgrav3's code unit if given (the km/s velocities are divided by it below), else km/s
        const double vtk = par->vel_to_kms > 0 ? par->vel_to_kms : 1.0;
        h.vel_to_kms = vtk;
        const bool with_pot = pot != nullptr && par->pot_step_kms2 > 0;
        if (with_pot) {
            h.pot_step = par->pot_step_kms2;
            h.pot_to_kms2 = par->pot_to_kms2;
        }
        h.box_size = par->boxsize;
        h.redshift = 1.0 / par->a - 1.0;
        h.time = par->time_code > 0 ? par->time_code : par->a; // pkdgrav3 code time (else the scale factor)
        h.omega_m = par->omega_m;
        h.omega_l = par->omega_l;
        h.h = par->h;
        if (par->n_subsamples < 1 || par->n_subsamples > snapcomp::MAX_SUBSAMPLES)
            throw std::runtime_error("pkc: 1 to 16 subsamples");
        h.n_subsamples = uint32_t(par->n_subsamples);
        double sum = 0;
        for (int k = 0; k < par->n_subsamples; ++k) sum += h.percents[k] = par->percents[k];
        if (std::fabs(sum - 100.0) > 1e-9) throw std::runtime_error("pkc: subsample percents must sum to 100");
        h.subsample_seed = par->subsample_seed;
        h.writer = uint32_t(rank);
        h.n_writers = uint32_t(nranks);
        h.block_size = par->block_size;
        h.zstd_level = par->zstd_level;
        h.step = par->step;
        h.has_cosmology = true;
        h.omega_b = par->omega_b;
        h.omega_rad = 0;
        h.omega_de = 0;
        h.w0 = -1;
        h.wa = 0;
        h.sigma8 = par->sigma8;
        h.n_s = par->n_s;
        h.pivot = par->pivot;
        h.info = par->info ? par->info : "";
        if (h.info.size() > 3711) throw std::runtime_error("pkc: info text too long");

        snapcomp::SubsampleTable table(par->percents, par->n_subsamples, par->subsample_seed);
        // only the leading nsub subsamples get files (n_write); the header keeps all of them
        const int nsub = (par->n_write > 0 && par->n_write < par->n_subsamples) ? par->n_write : par->n_subsamples;
        for (int k = 0; k < nsub; ++k)
            for (int j = 0; j < k; ++j)
                if (file_name(par->prefix, par->percents[k], rank) == file_name(par->prefix, par->percents[j], rank))
                    throw std::runtime_error("pkc: subsamples " + std::to_string(j) + " and " + std::to_string(k) +
                                             " would have the same file name (equal percents)");
        std::vector<std::unique_ptr<snapcomp::FileWriter>> writers(nsub);
        for (int k = 0; k < nsub; ++k) {
            snapcomp::Header hk = h;
            hk.subsample = uint32_t(k);
            writers[k] = std::make_unique<snapcomp::FileWriter>(file_name(par->prefix, par->percents[k], rank), hk);
        }

        const uint64_t N = par->lattice_n;
        const double L = par->boxsize;
        const double shift = 0.5 / double(N); // half a cell, box units
        const size_t B = par->block_size;
        std::string err;
        double t_enc = 0, t_wr = 0;
        uint64_t nbytes = 0, nwritten = 0;

#pragma omp parallel reduction(+ : t_enc, t_wr, nbytes, nwritten)
        {
            int T = 1, t = 0;
#ifdef _OPENMP
            T = omp_get_num_threads();
            t = omp_get_thread_num();
#endif
            const size_t i0 = np * size_t(t) / size_t(T), i1 = np * size_t(t + 1) / size_t(T);
            try {
                snapcomp::BlockEncoder enc(h);
                std::vector<double> bp;
                std::vector<float> bv;
                std::vector<uint64_t> bi;
                std::vector<float> bq;
                bp.reserve(3 * B);
                bv.reserve(3 * B);
                bi.reserve(B);
                // one pass per subsample keeps the scratch to one block (as pkdgrav3)
                for (int k = 0; k < nsub; ++k) {
                    auto flush = [&] {
                        if (bi.empty()) return;
                        auto e0 = clock::now();
                        const auto& blk = enc.encode(bi.size(), bp.data(), bv.data(), bi.data(), with_pot ? bq.data() : nullptr);
                        auto e1 = clock::now();
                        writers[k]->append(blk.data(), blk.size(), uint32_t(bi.size()), uint32_t(t));
                        t_enc += std::chrono::duration<double>(e1 - e0).count();
                        t_wr += std::chrono::duration<double>(clock::now() - e1).count();
                        nbytes += blk.size();
                        nwritten += bi.size();
                        bp.clear(), bv.clear(), bi.clear(), bq.clear();
                    };
                    for (size_t i = i0; i < i1; ++i) {
                        // FastPM ID iz + N (iy + N ix) -> pkdgrav3 ID ix + N (iy + N iz)
                        const uint64_t f = id[i];
                        const uint64_t iz = f % N, iy = (f / N) % N, ix = f / (N * N);
                        const uint64_t pid = ix + N * (iy + N * iz);
                        if (table(pid) != k) continue;
                        for (int d = 0; d < 3; ++d) {
                            double xd = x_is_float ? (double) ((const float (*)[3]) xv)[i][d] : ((const double (*)[3]) xv)[i][d];
                            double u = xd / L + shift - 0.5; // pkdgrav3 box units
                            bp.push_back(u - std::floor(u + 0.5)); // periodic wrap into [-0.5, 0.5)
                            bv.push_back(float(double(v[i][d]) / vtk));
                        }
                        bi.push_back(pid);
                        if (with_pot) bq.push_back(float((double(pot[i]) * par->pot_scale + par->pot_offset_kms2) / par->pot_to_kms2));
                        if (bi.size() == B) flush();
                    }
                    flush();
                }
            } catch (const std::exception& e) {
#pragma omp critical(pkc_err)
                err = e.what();
            }
        }
        if (!err.empty()) throw std::runtime_error(err);
        for (auto& w : writers) w->close();
        st.nbytes = nbytes;
        st.nwritten = nwritten;
        st.nseen = np;
        st.t_encode = t_enc;
        st.t_write = t_wr;
    } catch (const std::exception& e) {
        if (errbuf && errlen) std::snprintf(errbuf, errlen, "%s", e.what());
        return 1;
    }
    st.t_wall = std::chrono::duration<double>(clock::now() - t0).count();
    if (stats) *stats = st;
    return 0;
}
