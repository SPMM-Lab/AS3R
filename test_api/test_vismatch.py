from as3r import register_pair, reconstruct_pair
from as3r.io.afm import load_afm_xyz
from as3r.io.sem import load_sem_csv

afm = load_afm_xyz("/workspace/storage/data/AS3DR/AFM/standard_sample/2026-11-16[15h19m28.262s]v2.txt")
sem = load_sem_csv("/workspace/storage/data/AS3DR/SEM/standard_sample/1/ETD-SE_25000X_3072P_3kV_20261214_sample_CH1_6805.csv")

registration = register_pair(
    afm=afm,
    sem=sem,
    registration_method="vismatch",
    matcher_name="minima-loftr",
    device="cuda",
    max_image_size=512,
    ransac_reproj_threshold=80.0,
    output_dir="/workspace/storage/outputs/test_vismatch/registration",
)

result = reconstruct_pair(
    afm=afm,
    sem=sem,
    transform=registration.transform,
    reconstruction_method="joint_bilateral_upsampling",
    scale_factor=2,
    output_dir="/workspace/storage/outputs/test_vismatch/reconstruction",
)

print(result.textured_mesh_path)