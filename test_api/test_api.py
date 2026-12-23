from as3r import register_pair, reconstruct_pair

afm_path = "/workspace/storage/data/AS3DR/AFM/standard_sample/standard_sample_20nm_height_3um_period_clear/2026-11-16[15h19m28.262s].txt"
sem_path = "/workspace/storage/data/AS3DR/SEM/standard_sample/1/ETD-SE_25000X_3072P_3kV_20261214_sample_CH1_6805.csv"
scan_half = "first"  # Use "last" if the forward scan is in the second half.

registration = register_pair(
    afm_path=afm_path,
    sem_path=sem_path,
    landmarks="/workspace/storage/outputs/registration/run_20261221_080959/landmarks/landmarks.json",
    forward_scan_half=scan_half,
    output_dir="/workspace/storage/outputs/test_apiv1/registration",
)

result = reconstruct_pair(
    afm_path=afm_path,
    sem_path=sem_path,
    transform=registration.transform,
    forward_scan_half=scan_half,
    output_dir="/workspace/storage/outputs/test_apiv1/reconstruction",

)

print(result.textured_mesh_path)