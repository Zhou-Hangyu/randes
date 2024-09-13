export HF_HOME=/scratch/hz477/hf

# Superposed Task Arithmetic

export CUDA_VISIBLE_DEVICES=0
mode=random_binary_diagonal_matrix
# diff_across_layers=True
diff_across_layers=False
target_layer="[mlp_w,attn_w]"
# target_layer="[mlp_w]"
shift_layers=1

# for random_seed in 42 43 44 45 46
for random_seed in 42
do
    # for scaling_factor in 0.1 0.3 0.5 0.7 0.9 1.1
    for scaling_factor in 0.5 0.7 0.3 0.9 0.1 1.1
    # for scaling_factor in 0.3
    do
        fusion_bench \
            method=superposed_task_arithmetic \
                method.scaling_factor=$scaling_factor \
                method.mode=$mode \
                method.target_layer=$target_layer \
                method.random_seed=$random_seed \
                method.different_across_layers=$diff_across_layers \
                method.shift_layers=$shift_layers \
            modelpool=clip-vit-base-patch32_TA8 \
            taskpool=clip-vit-classification_TA8 \
            save_report=outputs/fusionbench/clip-vit-base-patch32_exp_superposed_task_arithmetic_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${diff_across_layers}_${scaling_factor}_${random_seed}_${shift_layers}.json
    done
done


# export CUDA_VISIBLE_DEVICES=0
# mode=columnwise_svd
# target_layer="[mlp_w,attn_w]"
# # target_layer="[mlp_w]"
# rank=2

# # for scaling_factor in 0.1 0.3 0.5 0.7 0.9 1.1
# for scaling_factor in 0.5 0.7 0.3 0.9 1.1 0.1
# do
#     fusion_bench \
#         method=superposed_task_arithmetic \
#             method.scaling_factor=$scaling_factor \
#             method.mode=$mode \
#             method.target_layer=$target_layer \
#             method.rank=$rank \
#         modelpool=clip-vit-base-patch32_TA8 \
#         taskpool=clip-vit-classification_TA8 \
#         save_report=outputs/fusionbench/clip-vit-base-patch32_exp_superposed_task_arithmetic_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${scaling_factor}_${rank}.json
# done


# # Task Arithmetic
# fusion_bench \
#     method=task_arithmetic \
#         method.scaling_factor=0.3 \
#     modelpool=clip-vit-base-patch32_TA8 \
#     taskpool=clip-vit-classification_TA8 \
#     save_report=outputs/clip-vit-base-patch32_exp_task_arithmetic.json
