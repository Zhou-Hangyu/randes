export HF_HOME=/scratch/hz477/hf

# Superposed Task Arithmetic
fusion_bench \
    method=superposed_task_arithmetic \
        method.scaling_factor=0.3 \
        method.mode=random_binary_diagonal_matrix \
    modelpool=clip-vit-base-patch32_TA8 \
    taskpool=clip-vit-classification_TA8 \
    save_report=outputs/clip-vit-base-patch32_exp_superposed_task_arithmetic_b.json


# # Task Arithmetic
# fusion_bench \
#     method=task_arithmetic \
#         method.scaling_factor=0.3 \
#     modelpool=clip-vit-base-patch32_TA8 \
#     taskpool=clip-vit-classification_TA8 \
#     save_report=outputs/clip-vit-base-patch32_exp_task_arithmetic.json
