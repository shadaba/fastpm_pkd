----------------------------------------------------
-- This is the main LUA runtime library of FastPM.
--
-- Author: Yu Feng <rainwoodman@gmail.com> 2016
----------------------------------------------------

local config = require("lua-runtime-config")

local _NAME = ... or 'main'

local fastpm = {}

local schema = config.Schema()
schema.declare{name='nc',                type='int', required=true, help="Number of Particles Per side"}
schema.declare{name='boxsize',           type='number', required=true, help="Size of box in Mpc/h"}
schema.declare{name='time_step',         type='array:number',  required=true, help="Scaling factor of steps, can be linspace(start, end, Nsteps)." }
schema.declare{name='output_redshifts',  type='array:number',  required=false, help="Redshifts for outputs" }
schema.declare{name='aout',              type='array:number',  required=false, help='a of redshifts'}

-- set aout from output_redshifts
function schema.aout.action(aout)
    schema.output_redshifts.required = false
end

-- set aout from output_redshifts
function schema.output_redshifts.action(output_redshifts)
    local aout = {}
    if output_redshifts ~= nil then
        for i, z in pairs(output_redshifts) do
            aout[i] = 1.0 / (z + 1.)
        end
        schema.aout.default = aout
    end
end

-- Note: the order of variable declaration is important when applying scheme.variable.action later in this file.
schema.declare{name='omega_m',           type='number', required=false, help='This is depreciated. Please use Omega_m (uppercase O).'}
schema.declare{name='Omega_m',           type='number', required=false, help='Total matter (cdm + baryon + ncdm) density parameter at z=0'}
schema.declare{name='T_cmb',             type='number', required=false, default=0, help="CMB temperature in K, 0 to turn off radiation."}
schema.declare{name='h',                 type='number', required=true, default=0.7, help="Dimensionless Hubble parameter"}
schema.declare{name='Omega_k',           type='number', required=false, default=0, help="Curvature density parameter. (Omega_k > 0 is an open universe.)"}
schema.declare{name='w0',                type='number', required=false, default=-1, help="Dark energy equation of state 0th order parameter: w(a) = w0 + (1-a) wa."}
schema.declare{name='wa',                type='number', required=false, default=0, help="Dark energy equation of state 1st order parameter: w(a) = w0 + (1-a) wa."}
schema.declare{name='N_eff',             type='number', required=false, default=3.046}
schema.declare{name='N_nu',              type='number', required=false, default=0, help="Total number of neutrinos, massive and massless."}
schema.declare{name='m_ncdm',            type='array:number', required=false, default={}, help="Mass of ncdm particles in eV. Enter in descending order."}
schema.declare{name='pm_nc_factor',      type='array:number',  required=true, help="A list of {a, PM resolution}, "}
schema.declare{name='lpt_nc_factor',     type='number', required=false, default=1, help="PM resolution use in lpt and linear density field."}
schema.declare{name='np_alloc_factor',   type='number', required=true, help="Over allocation factor for load imbalance" }
schema.declare{name='compute_potential', type='boolean', required=false, default=false, help="Calculate the gravitional potential."}
schema.declare{name='n_shell',           type='number', required=false, default=10, help="Number of shells of FD distribution for ncdm splitting. Set n_shell=0 for no ncdm particles."}
schema.declare{name='lvk',               type='boolean', required=false, default=true, help="Use the low velocity kernel when splitting FD for ncdm."}
schema.declare{name='n_side',            type='number', required=false, default=3, help="This is N_fib for fibonacci sphere splitting, or number of sides in HEALPix splitting."}
schema.declare{name='every_ncdm',        type='number', required=false, default=4, help="Subsample ncdm from cdm every..."}
schema.declare{name='ncdm_sphere_scheme',type='enum', required=false, default="fibonacci", help="Split sphere with 'fibonacci' or 'healpix'?"}
schema.ncdm_sphere_scheme.choices = {
    healpix = 'FASTPM_NCDM_SPHERE_HEALPIX',
    fibonacci = 'FASTPM_NCDM_SPHERE_FIBONACCI',
}
schema.declare{name='ncdm_matterlike', type='boolean', required=false, default=true, help="Approximate ncdm as matter-like in the background? If true, Omega_ncdm~1/a^3."}
schema.declare{name='ncdm_freestreaming', type='boolean', required=false, default=true, help="Treat ncdm as free-streaming? If true, source terms ~Omega_c; if false, ~Omega_m."}

-- lra parameters
schema.declare{name='ncdm_linearresponse', type='boolean', required=false, default=false, help="Enable the linear response module for the neutrino contribution. Adds neutrinos to the code without needing extra particles."}
schema.declare{name='ncdm_transfer_redshift', type='number', required=false, help="Redshift of the neutrino transfer function for lra. This should be at the starting redshift of the simulation."}
schema.declare{name='ncdm_transfer_nu_file', type='file', required=false, help="File to store initial transfer function for linear response neutrinos. Needs to contain T_nu / T_cdm + b."}

schema.declare{name='growth_mode', type='enum', default='ODE', help="Evaluate growth factors using a Lambda+CDM-only approximation or with the full ODE. " ..
                                                                     "The full ODE is required for accurate results for runs with radiation or varying DE in the background, " ..
                                                                     "and can also be used for Lambda+CDM-only backgrounds. " ..
                                                                     "The LCDM approximation is included for backward compatibility."}
schema.growth_mode.choices = {
    LCDM = 'FASTPM_GROWTH_MODE_LCDM',
    ODE = 'FASTPM_GROWTH_MODE_ODE',
}

-- enforce Omega_m
function schema.omega_m.action (value)
    if value ~= nil then
        error("omega_m is depreciated, please use Omega_m (uppercase O) instead.")
    end
end

-- check for bad input
function schema.time_step.action (time_step)
    function schema.T_cmb.action (T_cmb)
        function schema.growth_mode.action (growth_mode)
            if T_cmb ~= 0 and growth_mode ~= 'ODE' then
                error("For a run with radiation (T_cmb > 0) use growth_mode='ODE' for accurate results.")
            end
            -- enforce a<0.00625 (hard coded) when using ODE growth mode
            if time_step[1] < 0.00625 and growth_mode == 'ODE' then
                error("Cannot start the simulation at a<0.00625 when growth_mode=='ODE'.")
            end
        end

        function schema.m_ncdm.action (m_ncdm)
            if #m_ncdm ~= 0 then
                for i=2, #m_ncdm do
                    if m_ncdm[i] > m_ncdm[1] then
                        error("Please input the heaviest ncdm particle first.")
                    end
                end
                function schema.n_shell.action (n_shell)
                    function schema.ncdm_freestreaming.action (ncdm_freestreaming)
                        function schema.ncdm_linearresponse.action (ncdm_linearresponse)
                            function schema.ncdm_transfer_redshift.action (ncdm_transfer_redshift)
                                if ncdm_freestreaming and n_shell ~= 0 then
                                     error("For free-streaming ncdm use n_shell = 0 to turn off ncdm particles.")
                                end
                                if ncdm_linearresponse and not ncdm_freestreaming then
                                    error("For linear-response neutrino approach must use free-streaming.")
                                end
                                if ncdm_linearresponse and time_step[1] ~= 1./(1+ncdm_transfer_redshift) then
                                     error("Redshift of the neutrino transfer function for lra should be at the starting redshift of the simulation.")
                                end
                            end
                        end
                    end
                end
                function schema.ncdm_matterlike.action (ncdm_matterlike)
                    if not ncdm_matterlike and T_cmb == 0 then
                         error("For a run with exact Omega_ncdm, T_cmb > 0 is required.")
                    end
                end
            end
        end
    end
end

-- Force calculation --
schema.declare{name='painter_type',        type='enum', default='cic', help="Type of painter."}
schema.declare{name='painter_support',     type='int', default=2, help="Support (size) of the painting kernel"}
schema.painter_type.choices = {
    cic = 'FASTPM_PAINTER_CIC',
    linear = 'FASTPM_PAINTER_LINEAR',
    lanczos = 'FASTPM_PAINTER_LANCZOS',
}
function schema.painter_type.action(painter_type)
    if painter_type ~= 'cic' then
        schema.painter_support.required = true
    end
end
schema.declare{name='force_mode',        type='enum', default='fastpm'}
schema.force_mode.choices = {
    cola = 'FASTPM_FORCE_COLA',
    zola = 'FASTPM_FORCE_FASTPM',
    fastpm = 'FASTPM_FORCE_FASTPM',
    pm   = 'FASTPM_FORCE_PM',
}
schema.declare{name='enforce_broadband_kmax',  type='int', default=4}

-- Primordial Non-Gaussianity --
schema.declare{name='f_nl_type', type='enum', default='none'}
schema.f_nl_type.choices = {
    ['local'] = 'FASTPM_FNL_LOCAL',
    ['none']  = 'FASTPM_FNL_NONE',
}
schema.declare{name='f_nl', type='number'}
schema.declare{name='kmax_primordial_over_knyquist', type='number', default=0.666} --0.25->0.667 This is enough to avoid the aliasing associated to phi^2. Using lower values affect the bispectrum at small scales and the clustering of low mass haloes.
schema.declare{name='scalar_amp', type='number'}
schema.declare{name='scalar_pivot', type='number'}
schema.declare{name='scalar_spectral_index', type='number'}
function schema.f_nl_type.action (f_nl_type)
    if f_nl_type ~= 'none' then
        schema.f_nl.required = true
        schema.scalar_amp.required = true
        schema.scalar_pivot.required = true
        schema.scalar_spectral_index.required = true
    end
end

-- Initial condition --
schema.declare{name='read_lineark',        type='string', help='lineark for cdm'}
schema.declare{name='read_powerspectrum', type='file', help='file to read the linear power spectrum for cdm.'}
schema.declare{name='read_linear_growth_rate', type ='file', help='file to read the linear growth rate (f_1) of cdm. If left empty, will use internal f_1.'}
schema.declare{name='linear_density_redshift', type='number', default=0, help='redshift of the input linear cdm density field. '}

schema.declare{name='read_lineark_ncdm', type='string', help='file to read the lineark of ncdm.'}
schema.declare{name='read_powerspectrum_ncdm', type='file', help='file to read the linear power spectrum of ncdm.'}
schema.declare{name='read_linear_growth_rate_ncdm', type ='file', help='file to read the linear growth rate (f_1) of ncdm. If left empty, will use internal f_1.'}
schema.declare{name='linear_density_redshift_ncdm', type='number', default=0, help='redshift of the input linear ncdm density field.'}

schema.declare{name='read_grafic',        type='string'}
schema.declare{name='read_runpbic',       type='string'}
schema.declare{name='read_whitenoisek',         type='string'}

schema.declare{name='sigma8',             type='number', default=0, help='normalize linear power spectrumt to sigma8(z); this shall be sigma8 at linear_density_redshift, not z=0.'}
schema.declare{name='random_seed',         type='int'}
schema.declare{name='pkdgrav3_seed',     type='int', default=0, help='If > 0, generate the white noise exactly as pkdgrav3 does with iSeed = pkdgrav3_seed (use read_powerspectrum with the P(k) pkdgrav3 uses, shift = false; pkdgrav3 positions = FastPM positions + 0.5 cell).'}
schema.declare{name='pkdgrav3_fixed',    type='boolean', default=false, help='pkdgrav3 bFixed: fixed-amplitude noise.'}
schema.declare{name='pkdgrav3_phase',    type='number', default=0, help='pkdgrav3 dFixedAmpPhasePI * pi (phase added with pkdgrav3_fixed).'}
function schema.pkdgrav3_seed.action (pkdgrav3_seed)
    if pkdgrav3_seed ~= nil and pkdgrav3_seed > 0 then
        schema.random_seed.required = false
        schema.read_powerspectrum.required = true
    end
end
schema.declare{name='shift',             type='boolean', default=false}
schema.declare{name='inverted_ic',             type='boolean', default=false}
schema.declare{name='remove_cosmic_variance',  type='boolean', default=false}

function schema.read_grafic.action (read_grafic)
    if read_grafic ~= nil then
        schema.random_seed.required = false
        schema.read_powerspectrum.required = true
    end
end

function schema.read_lineark.action (read_lineark)
    if read_lineark ~= nil then
        schema.random_seed.required = false
        schema.read_powerspectrum.required = false
    end
end
function schema.read_runpbic.action (read_runpbic)
    if read_runpbic ~= nil then
        schema.random_seed.required = false
        schema.read_powerspectrum.required = false
    end
end
function schema.read_whitenoisek.action (read_whitenoisek)
    if read_whitenoisek ~= nil then
        schema.random_seed.required = false
        schema.read_powerspectrum.required = true
    end
end

schema.declare{name='write_linearr',         type='string', help='Write linear field ICs in real space'}
schema.declare{name='write_lineark',         type='string', help='Write linear field ICs in Fourier space'}
schema.declare{name='write_whitenoisek',         type='string'}
schema.declare{name='write_runpbic',       type='string'}
schema.declare{name='write_powerspectrum', type='string'}
schema.declare{name='powerspectrum_every', type='int', default=1, help='The power spectrum of the force mesh (its log line, and the file of write_powerspectrum) at the first force and every n-th after it only; 0: never. Each is a pass over the force mesh (12 s per force at 2048^3 on 128 ranks, 4096^3 mesh).'}
schema.declare{name='write_snapshot',      type='string'}
schema.declare{name='write_nonlineark',      type='string'}
schema.declare{name='write_runpb_snapshot', type='string'}
schema.declare{name='particle_fraction',    type='number', default=1.0, help='Fraction of particles to save in the snapshot (sub-sampling)'}
schema.declare{name='force_realspace_gradient', type='boolean', default=false, help='Force with one mesh field: potential in place, 4-point difference gradient in real space at the particles (same as the 1_4 kernel up to rounding). Needs a force kernel (force_kernel_type, else kernel_type) 1_4, 1_4_DIFF0 or 3_4; not with pgdc or ncdm linear response.'}
schema.declare{name='force_readout_cores', type='int', default=0, help='With force_realspace_gradient and the CIC painter: the force readout on a budget of this many cores per node, shared by the ranks in proportion to their particles and ghosts (every rank at least one); the values do not depend on the threads. 0: the default OpenMP team (OMP_NUM_THREADS).'}
schema.declare{name='store_trim_slack', type='number', default=-1, help='If >= 0: after each domain decomposition return the memory of the particle slots above np * (1 + store_trim_slack) to the system. The store is an anonymous mmap, so unused slots cost address space only; with every rank on one node the resident particle memory follows the total particle number, and np_alloc_factor can cover the worst rank without costing memory. Negative: never release.'}
schema.declare{name='lean_store',       type='boolean', default=false, help='Do not store the per-particle mask and random number (5 bytes); not with write_fof, write_rfof, lc_write_usmesh or particle_fraction < 1. With a build using -DFASTPM_POS_PRECISION=32 positions are float: 44 bytes per particle slot.'}
schema.declare{name='write_pkc',        type='string', help='Prefix of compressed snapshots in pkdgrav3 snapcomp (.pkc) format, e.g. "out/snap": files <prefix>.<step>.s<pct>.<rank>.pkc, pkdgrav3 frame and IDs; <dir>/snapnames.txt lists the steps. Needs no sort_snapshot.'}
schema.declare{name='pkc_steps',        type='array:number', required=false, help='Step number for each output (same order as the sorted output scale factors); default: output index. Use the pkdgrav3 step numbers to reuse the pkdgrav3 file names.'}
schema.declare{name='halo_otf',          type='string', help='Directory for on-the-fly halo catalogues at every output: out_<snap>.fofso (FOF + spherical overdensity around the potential minimum, main progenitor), out_<snap>.links (particle-ID merger links), and sahyadri value-added out_<snap>.vahc/.tens/.vpot (vahc_fast.py definitions); <snap> is the output index among the sorted output scale factors. Needs compute_potential for potential centres and .vpot.'}
schema.declare{name='halo_otf_ll',       type='number', default=0.2, help='FOF linking length in mean particle separations.'}
schema.declare{name='halo_otf_nmin',     type='int', default=20, help='Minimum FOF group size.'}
schema.declare{name='halo_otf_links',    type='boolean', default=true, help='Track particles between outputs (4 bytes per particle) and write merger links.'}
schema.declare{name='halo_otf_vahc',     type='boolean', default=true, help='Write .vahc and .vpot (and .tens with halo_otf_tens; needs the tables of pkdcompare/tools/otf_tables.py).'}
schema.declare{name='halo_otf_tens',     type='boolean', default=false, help='Also write out_<snap>.tens (tidal tensor components at the vahc scales; 6 floats per scale, the largest value-added file). The eigenvalues are in .vahc either way.'}
schema.declare{name='halo_otf_vahc_redshifts', type='array:number', required=false, help='Value-added tables only at the outputs at these redshifts (within 1e-3); default: every output.'}
schema.declare{name='halo_otf_pot_maxz', type='number', default=0.5, help='.vpot only at z <= this (pkdgrav3 dCompPotMaxRedshift).'}
schema.declare{name='halo_otf_pp_grid',  type='int', default=0, help='Value-added grid (sahyadri PP_GRID).'}
schema.declare{name='halo_otf_rgtab',    type='array:number', required=false, help='AddValue.RGtab (Mpc/h).'}
schema.declare{name='halo_otf_rg_norm',  type='number', default=0.894}
schema.declare{name='halo_otf_m_norm',   type='number', default=6.4173e13}
schema.declare{name='halo_otf_om_def',   type='number', default=0.276}
schema.declare{name='halo_otf_mmin',     type='number', default=0, help='AddValue.mmin (Msun/h): value-added quantities for M200b > mmin.'}
schema.declare{name='halo_otf_k2edges',  type='array:number', required=false, help='PowerSpectrum.k2_compare.'}
schema.declare{name='halo_otf_ktab',     type='array:number', required=false, help='PowerSpectrum.ktab.'}
schema.declare{name='halo_otf_isize',    type='array:number', required=false, help='PowerSpectrum.I_SIZE.'}
schema.declare{name='halo_otf_kmax_b1',  type='number', default=0.1, help='kmax of the b1 filter, h/Mpc (AddValue kmax).'}
schema.declare{name='halo_otf_ngap',     type='int', default=3, help='Merger links reach back over up to this many outputs (1..3): a halo that is missing at up to ngap - 1 outputs (below nmin, or bridged into a neighbour) keeps its branch.'}
schema.declare{name='halo_otf_link_fragments', type='boolean', default=true, help='A halo with no main progenitor that splits off a group its particles were in (FOF bridge) takes as progenitor the halo that merged into that group nearest its drifted position.'}
schema.declare{name='halo_otf_split_ll', type='number', default=0, help='> 0: split FOF groups into hosts. A second FOF at this linking length (mean separations; e.g. 0.1) finds dense cores; a core of >= nmin particles outside split_rfac x Rvir of every larger kept core becomes a host of its own (flags bit 9). 0: off.'}
schema.declare{name='halo_otf_split_rfac', type='number', default=1.0, help='Distance, in estimated Rvir of the larger core, beyond which a core is a separate host.'}
schema.declare{name='halo_otf_split_hyst', type='number', default=0, help='Hysteresis of the split: a core whose particles were mostly in a split host at the previous output stays a host beyond split_hyst x the distance above. 0: off (default; 0.5 adds split hosts that Rockstar does not have, see notes).'}
schema.declare{name='halo_otf_track_cores', type='boolean', default=true, help='With the split: cores left inside their group (subhalos) are tracked internally from output to output (not written), so that a host which re-emerges from one takes as progenitor the last real halo it descends from.'}
schema.declare{name='halo_otf_split_rout', type='number', default=1.0, help='With the split: a group particle outside the cores joins the split host nearest in units of its estimated Rvir (unless the main core is nearer in those units) if it lies within split_rout times that radius. The radius comes from the core alone, about 0.7-0.8 of the true Rvir; 1: as before.'}
schema.declare{name='halo_otf_split_rsym', type='boolean', default=false, help='With the split: in the assignment of the outskirts, the main core is measured, like a split host, in units of the radius of its own core particles (about 0.7-0.8 of its Rvir), not of the radius of all group particles outside the other cores (about 1.05-1.1 of its Rvir). A particle between the main core and a split host then goes to the nearer of the two in units of comparable radii, as in the phase-space metric of Rockstar (each halo in units of its own size). false: as before.'}
schema.declare{name='halo_otf_split_vel', type='boolean', default=false, help='With the split: a group particle outside the cores goes to the kept core nearest in phase space, d^2/r^2 + |v - v_core|^2/sigma_core^2 (Rockstar metric: r the radius of the outskirt rule, v_core and sigma_core the mean velocity and 3D velocity dispersion of the core particles), not in position alone. It still joins a split host only within split_rout times that host radius in position. false: as before.'}
schema.declare{name='halo_otf_split_bound', type='boolean', default=false, help='With the split: a group particle outside the cores that lies within split_rout times the radius of a split host and is bound to its core, 1/2 |v - v_core + H a dx|^2 < G M_core / (a d) (point mass of the core particles, d softened to the split linking length), goes to that host (the nearest in units of the radius if several), before the competition with the main core. Subhalo first, as the 6D hierarchy of Rockstar keeps a small halo\'s cold particles together. false: as before.'}
schema.declare{name='halo_otf_dump_cores', type='boolean', default=false, help='Debug: at each output write the cores of the split (>= nmin particles, in groups of >= 2 nmin), one text file per rank, cores_<snap>.<rank>.txt next to the catalogues: position (pkdgrav3 frame), mean velocity, 3D dispersion, size, group size and the radius and size the acceptance used, and the decision (main, split host, rejected, with the distance to the core that rejected it in units of its radius).'}
schema.declare{name='halo_otf_split_racc', type='number', default=0, help='With the split, > 0: a core is tested against the main core with the smaller of the usual radius (Rvir of the group particles outside the other cores, which counts bridges and the outskirts of neighbours) and split_racc times the Rvir of the main core\'s own particles (about 0.7-0.8 of the true Rvir), so that a neighbour just outside the main\'s Rvir becomes a host. The main\'s outskirt radius is unchanged. 0: as before.'}
schema.declare{name='halo_otf_split_so', type='number', default=0, help='With the split, > 0: a core is tested against the main core with split_so times the main\'s SO radius (mean density Delta_vir times the mean matter density, outermost crossing, as the SO step) about the centre of mass of the main core, from the radial counts of all the group\'s particles, instead of the Rvir of the group particles outside the other cores (which counts bridges and the outskirts of neighbours, about 1.02-1.08 of the true Rvir). The test then follows the halo\'s actual radius at every redshift, as Rockstar\'s host rule. Overrides split_racc. The main\'s outskirt radius is unchanged. 0: as before.'}
schema.declare{name='halo_otf_split_ll2', type='number', default=0, help='With the split, > 0 (shorter than split_ll; e.g. 0.07): a third FOF at this linking length runs on the particles of the cores of >= 2 split_nmin2 particles. A core holding two or more finer cores of >= split_nmin2 particles (the dense centres of a halo and of a smaller one that split_ll links to it) is cut into fragments, one per finer core: each of its particles goes to the finer core it is in, or else to the one nearest in units of their sizes, d^2 / n^(2/3). The fragments, with their own size, centre of mass and mean velocity, then replace the core as mains, split hosts or rejected cores. 0: as before.'}
schema.declare{name='halo_otf_split_nmin2', type='int', default=0, help='With split_ll2: minimum size of the finer cores. 0: nmin.'}
schema.declare{name='halo_otf_fof_threads', type='int', default=0, help='Threads per rank for the FOF steps of halo_otf (the FOF, the split and split_ll2 FOFs; libfastpm/fof_slabs.c). 0: one thread, as before. With any value other than 0 every group is rooted at its smallest index, so the halos do not depend on the number of threads (their order differs from that with 0). The job must leave the threads cores to run on (no binding of a rank to one core).'}
schema.declare{name='halo_otf_fof_cores', type='int', default=0, help='> 0: instead of halo_otf_fof_threads, this many cores per node for the FOF steps of halo_otf, shared by the ranks of the node in proportion to their particles (every rank at least one): the ranks with the most particles, which set the time of the step, get the most threads. Use the cores of the job on the node.'}
schema.declare{name='halo_otf_field_threads', type='int', default=0, help='Threads per rank for the loops of the value-added fields of halo_otf: over the grids, particles and requests. Every rank gets the same number, as the FFTs wait for the slowest rank. 0: one thread, as before. With more than one the density deposit and the P(k) sums of b1 add in another order (float rounding).'}
schema.declare{name='halo_otf_field_fft_threads', type='int', default=0, help='Threads per rank for the FFTs of the value-added fields (pfft_plan_with_nthreads, and the OpenMP team on which FFTW runs them). 0: one, as before. On pawna 2 threads were slower than 1 (tools/fftbench.c, notes sec:fields).'}
schema.declare{name='halo_otf_field_grad', type='int', default=0, help='1: the tidal tensor (s_i s_j / s^2) and the Hessian (-s_i s_j) of every scale on pp_grid from 3 inverse FFTs, of the gradient (i s_j / s^2 and i s_j times the smoothed density), and central differences (f(n+1) - f(n-1)) / 2 at the halo cell, whose symbol is i s with s = sin(2 pi m / G): the same quantities as the 6 inverse FFTs per tensor of 0 (as before), to float rounding of the gradient. Coarse grids are unchanged.'}
schema.declare{name='halo_otf_so_excl', type='boolean', default=false, help='SO masses and radii, Vmax, rs, the core velocity and the moments within Rvir (vrms, Xoff, Voff, J, rhalf) count no particle that belongs to another halo of this output (its FOF group or split host; the cores tracked inside a halo count for it). Particles in no halo count for every sphere. As Rockstar with STRICT_SO_MASSES = 0. The .vpot sphere counts and potentials keep every particle. Needs halo_otf_links.'}
schema.declare{name='halo_otf_coarse',   type='number', default=4, help='Smoothing scales R with coarse L/R < pp_grid use a coarse grid of >= this many cells per L/R (tricubic readout); 0 = every scale on pp_grid as vahc_fast.'}
schema.declare{name='halo_otf_tiny',     type='number', default=1e-15}
schema.declare{name='pkc_pot_step',     type='number', default=0, help='Store the potential in .pkc with this quantum, (km/s)^2 (pkdgrav3 dCompPotStep; production 100); 0: no potential. Needs compute_potential. The stored value is the PM potential plus pkdgrav3 softened self term -(105/64) m/eps for eps = pkc_softening_kpch, which readers (vahc_fast self_term) remove again.'}
schema.declare{name='pkc_pot_maxz',     type='number', default=1e30, help='Potential only in outputs at z <= this (pkdgrav3 dCompPotMaxRedshift; production 0.5).'}
schema.declare{name='pkc_softening_kpch', type='number', default=-1, help='Softening written to the .pkc info for the self term, kpc/h; negative: 1/60 of the mean particle spacing (Sahyadri production).'}
schema.declare{name='pkc_subsamples',   type='array:number', default={1, 3, 5, 9, 10, 12, 15, 20, 25}, help='Subsample percents (sum 100), as pkdgrav3 lstCompSubsamples. Files .sNN (whole percents, as pkdgrav3) or .s0p1 (0.1%).'}
schema.declare{name='pkc_write_percent', type='number', default=100, help='Write only the leading subsamples that add up to this percent, e.g. 0.8 with pkc_subsamples = {0.1, 0.2, 0.5, 99.2}: three files of 0.1, 0.2 and 0.5%. Must equal a sum of leading pkc_subsamples.'}
schema.declare{name='pkc_full_z',       type='array:number', required=false, help='Write every subsample at the outputs nearest these redshifts (as the run manager KEEP_FULL_Z).'}
schema.declare{name='pkc_pos_step',     type='number', default=1.95, help='Position quantum, kpc/h (pkdgrav3 dCompPosStep).'}
schema.declare{name='pkc_vel_step',     type='number', default=2.44, help='Velocity quantum, km/s (pkdgrav3 dCompVelStep).'}
schema.declare{name='pkc_block_size',   type='int', default=65536, help='Particles per block (pkdgrav3 iCompBlockSize).'}
schema.declare{name='pkc_level',        type='int', default=3, help='zstd level (pkdgrav3 iCompLevel).'}
schema.declare{name='pkc_seed',         type='int', default=0, help='Subsample seed (pkdgrav3 iCompSubsampleSeed).'}
schema.declare{name='pkc_sim_name',     type='string', default='', help='Simulation name stored in the .pkc info.'}
schema.declare{name='pkc_n_s',          type='number', default=0, help='n_s stored in the .pkc header (information only).'}
schema.declare{name='pkc_sigma8',       type='number', default=0, help='sigma8 (z = 0) stored in the .pkc header (information only).'}
schema.declare{name='pkc_omega_b',      type='number', default=0, help='Omega_b stored in the .pkc header (information only).'}
schema.declare{name='sort_snapshot',    type='boolean', default=true, help='sort snapshots by ID; very large communication is incurred during snapshots.'}

schema.declare{name='write_fof',      type='string', help='Path to save the fof catalog, will be in the FOF-0.200 dataset. (or other linking length).'}
schema.declare{name='fof_linkinglength',      type='number', default=0.2, help='linking length of FOF; in units of particle mean separation.'}
schema.declare{name='fof_nmin',      type='number', default=20, help='threshold for making into the FOF catalog.'}
schema.declare{name='fof_kdtree_thresh',      type='number', default=8, help='threshold for spliting a kdtree node. KDTree is used in fof. smaller uses more memory but fof runs faster.'}

schema.declare{name='write_rfof',      type='string', help='path to save the RFOF dataset; parameter defualts are fitted for Illustris sep=0.3 Mpc/h, 40 steps.'}
schema.declare{name='rfof_kdtree_thresh',      type='number', default=8, help='threshold for splitting a kdtree node.'}
schema.declare{name='rfof_linkinglength',      type='number', default=0.2, help='base linking length (0.2 in eq 2.4)'}
schema.declare{name='rfof_nmin',      type='number', default=8, help='threshold for making into the R-FOF catalog.'}
schema.declare{name='rfof_l1',      type='number', default=0.25, help=''}
schema.declare{name='rfof_l6',      type='number', default=0.24, help=''}
schema.declare{name='rfof_a1',      type='number', default=0.012, help=''}
schema.declare{name='rfof_a2',      type='number', default=0.06, help=''}
schema.declare{name='rfof_b1',      type='number', default=7.02, help=''}
schema.declare{name='rfof_b2',      type='number', default=6.025, help=''}

schema.declare{name='lc_amin',
            type='number', help='min scale factor for truncation of lightcone.'}
schema.declare{name='lc_amax',
            type='number', help='max scale factor for truncation of lightcone.'}

schema.declare{name='lc_write_usmesh',         type='string', help='file name base for writing the particle lightcone'}
schema.declare{name='lc_usmesh_nslices',   type='number', default=256, help='Number of slices in AemitIndex attribute of lightcone data sets. also controls number of slices in healpix maps.'}

schema.declare{name='lc_usmesh_alloc_factor',     type='number', default=1.0,
                    help='allocation factor for the unstructured mesh, relative to alloc_factor. Use smaller number to ease OOM errors in lightcone.'}

schema.declare{name='lc_usmesh_fof_padding',     type='number', default=10.0,
                    help='padding in the line of sight direction for light cone fof. roughly the size of a halo.'}

schema.declare{name='lc_usmesh_ell_limit',    type='number', default=0,
               help='Subsample particle fraction depending on redshift, to match the ell. 0 to use particle_fraction for all redshifts'}

schema.declare{name='lc_usmesh_healpix_nside',     type='number', default=0, help='nside for healpix map. particle ID is slice_id * npix + ipix.'}

schema.declare{name='lc_usmesh_tiles',     type='array:number',
        default={
            {0, 0, 0},
        },
        help=[[tiling of the simulation box, in units of box edges.
              all tiles will be considered during lightcone construction.
              tiling occurs before the glmatrix.]]
        }

schema.declare{name='dh_factor',    type='number', default=1.0, help='Scale Hubble distance to amplify the lightcone effect'}
schema.declare{name='lc_fov',     type='number', default=0.0, help=' field of view of the sky in degrees. 0 for flat sky and 360 for full sky. The beam is along the z-direction after glmatrix.'}
schema.declare{name='lc_octants',     type='array:number', default={0, 1, 2, 3, 4, 5, 6, 7},
            help='list of octants to include when fov>=360 degrees.'}

schema.declare{name='lc_glmatrix',     type='array:number',
        default={
            {1, 0, 0, 0,},
            {0, 1, 0, 0,},
            {0, 0, 1, 0,},
            {0, 0, 0, 1,},
        },
        help=[[transformation matrix to move simulation coordinate (x, y, z, 1) to the observer coordinate with a left dot product.
               The observer is sitting at z=0 in the observer coordinate. The last column of the matrix is the translation in Mpc/h.
               use the translation and rotation methods provide in the intepreter to build the matrix. ]]}

schema.declare{name='za',                      type='boolean', default=false, help='use ZA initial condition not 2LPT'}

schema.declare{name='kernel_type',             type='enum', default="1_4", help='Force kernel; affects low mass halos 3_4 gives more low mass halos; 1_4 is consistent with fastpm-python.'}
schema.kernel_type.choices = {
    ['1_4'] = 'FASTPM_KERNEL_1_4',  -- consistent with fastpm-python
    ['1_4_DIFF0'] = 'FASTPM_KERNEL_1_4_DIFF0',  -- consistent with fastpm-python -- DIFF0 shown to work better important for fNL. DIFF is only used for ICs (and PGD).
    ['3_4'] = 'FASTPM_KERNEL_3_4',  -- legacy fastpm
    ['gadget'] = 'FASTPM_KERNEL_GADGET', -- GADGET long range without exp smoothing.
    ['5_4'] = 'FASTPM_KERNEL_5_4',  -- very bad do not use
    ['eastwood'] = 'FASTPM_KERNEL_EASTWOOD',
    ['naive'] = 'FASTPM_KERNEL_NAIVE',
    ['3_2'] = 'FASTPM_KERNEL_3_2',
}
schema.declare{name='force_kernel_type',       type='enum', required=false, help='Kernel of the PM force alone, if given; kernel_type then sets only the 2LPT ICs (keep 1_4_DIFF0 there for ICs matched to pkdgrav3). '
    .. '3_4 = finite-difference Laplacian Green function (1/k_eff^2, k_eff = 2 sin(k h/2)/h) with the 4-point gradient: more force near the mesh scale, more low mass halos; same cost as 1_4.'}
schema.force_kernel_type.choices = {
    ['1_4'] = 'FASTPM_KERNEL_1_4',
    ['1_4_DIFF0'] = 'FASTPM_KERNEL_1_4_DIFF0',
    ['3_4'] = 'FASTPM_KERNEL_3_4',
    ['gadget'] = 'FASTPM_KERNEL_GADGET',
    ['5_4'] = 'FASTPM_KERNEL_5_4',
    ['eastwood'] = 'FASTPM_KERNEL_EASTWOOD',
    ['naive'] = 'FASTPM_KERNEL_NAIVE',
    ['3_2'] = 'FASTPM_KERNEL_3_2',
}
schema.declare{name='force_softening_type',             type='enum', default="none", help='Softening kernel (wipes out small scale force), very little effect)'}
schema.force_softening_type.choices = {
    none = 'FASTPM_SOFTENING_NONE',
    gaussian = 'FASTPM_SOFTENING_GAUSSIAN',
    gadget_long_range = 'FASTPM_SOFTENING_GADGET_LONG_RANGE',
    gaussian36 = 'FASTPM_SOFTENING_GAUSSIAN36',
    twothird = 'FASTPM_SOFTENING_TWO_THIRD',
}

schema.declare{name='constraints',      type='array:number',  help="A list of {x, y, z, peak-sigma}, giving the constraints in MPC/h units. "}
function schema.constraints.action (constraints)
    if constraints == nil then
        return
    end
    for i,v in pairs(constraints) do
        if #v ~= 4 then
            error("contraints must be a list of 4-vectors (x, y, z, peak-sigma)")
        end
    end
end
schema.declare{name='set_mode_method',  type='string', default="override", help="override or relative"}
schema.declare{name='set_mode',         type='array:number', help="A list of {kix, kiy, kiz, ri, value}, set the IC mode at integer k (ri for real and imag) to value"}

function schema.set_mode.action (set_mode)
    if set_mode == nil then
        return
    end
    for i,v in pairs(set_mode) do
        if #v ~= 5 then
            error("set_mode must be a list of 5-vectors (x, y, z, real_or_imag, value)")
        end
        if v[4] ~= 1 and v[4] ~=0 then
            error("the fourth component specifies real or imag part of the mode. must be 0 or 1")
        end
    end
end

schema.declare{name='pgdc',              type='boolean', default=false, help="if enable pgd correction"}
schema.declare{name='pgdc_alpha0',           type='number', default=0.8, help="alpha parameter in pgd correction"}
schema.declare{name='pgdc_A',           type='number', default=4.0, help="alpha parameter in pgd correction"}
schema.declare{name='pgdc_B',           type='number', default=8.0, help="alpha parameter in pgd correction"}
schema.declare{name='pgdc_kl',           type='number', default=2.0, help="filter large scale parameter in pgd correction"}
schema.declare{name='pgdc_ks',           type='number', default=10.0, help="filter small scale parameter in pgd correction"}

function fastpm.translation(dx, dy, dz)
-- generate a translation gl matrix that shifts the coordinates
    return {
        {1, 0, 0, dx},
        {0, 1, 0, dy},
        {0, 0, 1, dz},
        {0, 0, 0, 1 },
        }
end

function fastpm.outerproduct(a, b, c)
-- generate a list that is outer product of elements of a, b, c
    local r = {}
    for i=1, #a do
        for j=1, #b do
            for k=1, #c do
                r[#r + 1] = {a[i], b[j], c[k]}
            end
        end
    end
    return r
end

function fastpm.linspace(a, e, N, endpoint)
-- Similar to numpy.linspace always append the end
--
-- https://mail.scipy.org/pipermail/numpy-discussion/2016-February/075065.html
    if endpoint == nil then
        endpoint = true
    end

    local r = {}

    if endpoint then
        N1 = N - 1
    else
        N1 = N
    end

    for i=1,N do
        r[i] = 1.0 * (e - a) * (i - 1) / N1 + a
    end

    if endpoint then
        r[N] = e
    end
    return r
end

function fastpm.logspace(a, e, N)
-- a and end are in log10.
-- Returns N elements, including e.
    local r
    r = fastpm.linspace(a, e, N)
    for i, j in pairs(r) do
        r[i] = math.pow(10, j)
    end
    return r
end
function fastpm.blendspace(a, e, a1, a2)
    local r = {}
    local a = a
    local i = 1
    while a < e do
        r[i] = a
        dlna = math.pow(math.pow(1/a1, 2) + math.pow(a/a2, 2), -0.5)
        a = math.exp(math.log(a) + dlna)
        i = i + 1
    end
    r[i] = e
    return r
end

function fastpm.loglinspace(a, m, e, Nlog, Nlin)
-- Take Nlog log steps between a and m,
-- then Nlin lin steps between m and e.
-- a, m, ane e are in linear units.
    local r
    local s
    local t = {}
    local n = 0
    r = fastpm.logspace(math.log10(a), math.log10(m), Nlog+1)
    s = fastpm.linspace(m, e, Nlin+1)
    for i=1,#r do n=n+1; t[n]=r[i] end
    for i=2,#s do n=n+1; t[n]=s[i] end  -- ignore duplicate entry on boundary
    return t
end

function fastpm.test()
    ns = {
        __file__ = "standard.lua",
        boxsize = 384.0,
        cola_stdda = true,
        force_softening_type = "none",
        enforce_broadband_kmax = 4,
        f_nl = 0.100000000000000006,
        f_nl_type = "local",
        force_mode = "pm",
        h = 0.677400000000000002,
        inverted_ic = false,
        kernel_type = "3_4",
        nc = 128,
        np_alloc_factor = 4.0,
        omega_m = 0.30749399999999999,
        prefix = "results-za-nongaussian",
        random_seed = 100,
        read_powerspectrum = "powerspec.txt",
        remove_cosmic_variance = false,
        scalar_amp = 0.000000002441,
        scalar_pivot = 0.002,
        scalar_spectral_index = 0.966700000000000004,
        sigma8 = 0,
        write_lineark = "results-za-nongaussian/lineark",
        write_nonlineark = "results-za-nongaussian/nonlineark",
        write_powerspectrum = "results-za-nongaussian/powerspec",
        write_snapshot = "results-za-nongaussian/fastpm",
        write_whitenoisek = "results-za-nongaussian/whitenoisek",
        za = true,
        args = {
            "standard.lua",
            "za",
            "nongaussian",
        },
        change_pm = {
            0,
        },
        output_redshifts = {
            9.0,
            0.0,
        },
        pm_nc_factor = {
            2,
        },
        time_step = {
            1.0,
        },
    }
    schema.print()
    for i,k in pairs(schema.bind(ns)) do
        print(i, k)
    end
end

fastpm.schema = schema

--
-- The main functions, must be a global symbol
--
function _parse_runmain(filename, ...)

    local fastpm = require('lua-runtime-fastpm')
    local config = require('lua-runtime-config')

    local globals = setmetatable({}, {__index=_G})

    globals.fastpm = fastpm
    globals.logspace = fastpm.logspace
    globals.linspace = fastpm.linspace
    globals.loglinspace = fastpm.loglinspace

    return config.parse(fastpm.schema, filename, true, globals, {...})
end

function _parse(filename, ...)

    local fastpm = require('lua-runtime-fastpm')
    local config = require('lua-runtime-config')

    local globals = setmetatable({}, {__index=_G})
    globals.fastpm = fastpm
    globals.logspace = fastpm.logspace
    globals.linspace = fastpm.linspace
    globals.loglinspace = fastpm.loglinspace

    return config.parse(fastpm.schema, filename, false, globals, {...})
end

function _help(filename, ...)

    local fastpm = require('lua-runtime-fastpm')
    local config = require('lua-runtime-config')

    return fastpm.schema.format_help()
end

return fastpm
