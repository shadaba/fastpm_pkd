# pkdgrav3 parameter file of the Sahyadri run Sahyadri_L200N2048/default2048/r3 (seed 63048), written by setup_production.py 2026-11-13T22:53:36
from accuracy import classic_theta_switch, classic_replicas_switch
achOutName      = "snap"
# snapshots (.pkc) in compressed/, checkpoints in checkpoints/. With SIM_STAGING=1 (run.conf) the job
# overrides both with the node-local staging directory; the drain copies the files to these directories.
achIoPath       = "compressed/{name}.{step:05d}{type}"
achCheckpointPath = "checkpoints/{name}.{step:05d}{type}"

# initial conditions: 2LPT at z = 49 with the CLASS P(k) of /user/shadab/sahyadri_prod/sahyadri-sandbox/scripts/pkdgrav3_pipeline/production/cosmologies/default.cosmo at that redshift
# (pegasus production gave the same table to NGenIC); dSigma8 makes pkdgrav3 reproduce it at z = 49
achTfFile       = "/user/shadab/sahyadri_scratch/sims/Sahyadri_L200N2048/default2048/transfer_pkdgrav3.dat"
nGrid           = 2048
dBoxSize        = 200
iLPT            = 2
iSeed           = 63048
dRedFrom        = 49

# cosmology: Sahyadri default: flat LCDM, Om=0.3137721 Ob=0.0493017 h=0.6736 ns=0.9649 As=2.098903e-9 (CLASS P(k) at z=49)
h               = 0.6736
dOmega0         = 0.3137721
dLambda         = 0.6862279
dSpectral       = 0.9649
dSigma8         = 0.83048239     # linear sigma8 at z = 0 (sigma8 of the CLASS P(k) at z = 49: 0.02110214)

# gravity: as the 256^3 reference run (swarajit pkdgrav3_n256_gadget4ic_v4_corrected/examples/cosmology_test.par)
dSoft           = 8.138020833e-06   # box units = 0.0016276 Mpc/h comoving = 1/60 of the mean spacing
bComove         = True
bPeriodic       = True
bEwald          = True
bEpsAccStep     = True
dEta            = 0.3
dTheta          = classic_theta_switch()
nReplicas       = classic_replicas_switch()
bNewKDK         = True

# 101 outputs at the scale factors of /user/shadab/sahyadri_prod/sahyadri-sandbox/scripts/pkdgrav3_pipeline/production/sahyadri_outputs_a.txt; top-level steps of ~0.0004615 in a
nSteps          = [124, 20, 20, 20, 20, 21, 20, 19, 21, 19, 20, 20, 20, 21, 20, 19, 20, 21, 20, 21, 19, 20, 21, 19, 22, 18, 21, 21, 19, 20, 20, 21, 18, 22, 19, 20, 20, 21, 21, 18, 22, 19, 19, 23, 20, 20, 16, 21, 21, 17, 22, 18, 23, 19, 19, 19, 24, 20, 20, 20, 16, 21, 21, 22, 16, 22, 17, 23, 17, 23, 18, 18, 24, 19, 19, 19, 19, 26, 20, 20, 20, 20, 14, 21, 21, 21, 22, 22, 15, 22, 22, 15, 23, 23, 16, 24, 16, 24, 16, 25, 16]
dRedTo          = [11.98045497, 10.61915522, 9.480391177, 8.562201329, 7.791370328, 7.113615379, 6.545544051, 6.071067812, 5.62642742, 5.257375098, 4.908876781, 4.60114516, 4.329762698, 4.071529054, 3.844278612, 3.644922356, 3.453770193, 3.270484501, 3.110414757, 2.956344876, 2.822625817, 2.69342628, 2.568593511, 2.461177552, 2.344194473, 2.255948088, 2.157942869, 2.062887643, 1.982064364, 1.903373845, 1.826759806, 1.752167453, 1.689799771, 1.618821511, 1.55947562, 1.501474585, 1.444787928, 1.389385864, 1.335239283, 1.291055636, 1.239137345, 1.196771984, 1.155208193, 1.106368382, 1.066515062, 1.027415783, 0.9966696725, 0.9588918958, 0.9218288894, 0.8926840225, 0.8568736952, 0.8287138849, 0.7941138979, 0.7669058508, 0.7401104185, 0.7137213435, 0.6812970606, 0.6557999004, 0.630689409, 0.6059597225, 0.5876588836, 0.5635817625, 0.539869775, 0.516517384, 0.4992357922, 0.4764996225, 0.4596740563, 0.4375378471, 0.4211562728, 0.3996041925, 0.3836548941, 0.3678873471, 0.3471430993, 0.3317916254, 0.3166150903, 0.3016115007, 0.2867788856, 0.2672646616, 0.2528234486, 0.2385468015, 0.2244328451, 0.2104797254, 0.2012660933, 0.1875769722, 0.1740438464, 0.1606649384, 0.1474384909, 0.1343627663, 0.1257285026, 0.1129001759, 0.1002180354, 0.09184366617, 0.07940147675, 0.06710107327, 0.0589787756, 0.0469111006, 0.03894248, 0.02710313017, 0.01928527901, 0.007669934337, 0]
iOutInterval    = 1000000      # outputs only at the dRedTo boundaries
iCheckInterval  = 250
iWallRunTime    = 9840         # minutes: PBS wall time 168 h minus 240 min for the last copies

# memory layout: ordered, particle ID = Lagrangian lattice index (no bMemParticleID)
bMemUnordered   = False
bMemParticleID  = False
bDoDensity      = False
bOverwrite      = True
bVDetails       = True

# compressed snapshots (.pkc), subsamples; potential at z <= 0.5
bCompressedOutput   = True
lstCompSubsamples   = [1, 3, 5, 9, 10, 12, 15, 20, 25]
dCompPotStep        = 100
dCompPotMaxRedshift = 0.5
achSimName      = "Sahyadri_L200N2048/default2048/r3"
achSimSet       = "Sahyadri"
achSimComment   = "Sahyadri default: flat LCDM, Om=0.3137721 Ob=0.0493017 h=0.6736 ns=0.9649 As=2.098903e-9 (CLASS P(k) at z=49)"
