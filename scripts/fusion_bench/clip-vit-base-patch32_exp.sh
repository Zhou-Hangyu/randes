export HF_HOME=/scratch/hz477/hf

# Superposed Task Arithmetic
mode=random_binary_diagonal_matrix
target_layer=mlp_w^attn_w

for scaling_factor in 0.1 0.3 0.5 0.7 0.9 1.1
do
    fusion_bench \
        method=superposed_task_arithmetic \
            method.scaling_factor=$scaling_factor \
            method.mode=$mode \
            method.target_layer=$target_layer \
        modelpool=clip-vit-base-patch32_TA8 \
        taskpool=clip-vit-classification_TA8 \
        save_report=outputs/fusionbench/clip-vit-base-patch32_exp_superposed_task_arithmetic_${mode}_${target_layer}_${scaling_factor}.json
done

# # Task Arithmetic
# fusion_bench \
#     method=task_arithmetic \
#         method.scaling_factor=0.3 \
#     modelpool=clip-vit-base-patch32_TA8 \
#     taskpool=clip-vit-classification_TA8 \
#     save_report=outputs/clip-vit-base-patch32_exp_task_arithmetic.json
