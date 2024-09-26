export HF_HOME=/scratch/hz477/hf

# Superposed Task Arithmetic

export CUDA_VISIBLE_DEVICES=0
mode=random_binary_diagonal_matrix
# mode=random_rotation_matrix
# diff_across_layers=True
diff_across_layers=False
# target_layer="[mlp_w,attn_w]"
# target_layer="[mlp_w]"
target_layer="[all]"
shift_layers=1
debug=2

# for random_seed in 42 43 44 45 46
# for random_seed in 43 44 45 46
for random_seed in 42
do
    # for scaling_factor in 0.1 0.3 0.5 0.7 0.9 1.1
    # for scaling_factor in 0.2 0.4 0.6 0.8 1.0 1.2
    for scaling_factor in 0.7 0.9 0.1 1.1 0.5 0.3 
    # for scaling_factor in 0.3
    do
        fusion_bench \
            method=superposed_task_arithmetic \
                method.scaling_factor=$scaling_factor \
                method.mode=$mode \
                method.verbose=1 \
                method.target_layer=$target_layer \
                method.random_seed=$random_seed \
                method.different_across_layers=$diff_across_layers \
                method.shift_layers=$shift_layers \
                method.debug=$debug \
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
# debug=0

# # for scaling_factor in 0.1 0.3 0.5 0.7 0.9 1.1
# for scaling_factor in 0.5 0.7 0.3 0.9 1.1 0.1
# do
#     fusion_bench \
#         method=superposed_task_arithmetic \
#             method.scaling_factor=$scaling_factor \
#             method.mode=$mode \
#             method.target_layer=$target_layer \
#             method.rank=$rank \
#             method.debug=$debug \
#         modelpool=clip-vit-base-patch32_TA8 \
#         taskpool=clip-vit-classification_TA8 \
#         save_report=outputs/fusionbench/clip-vit-base-patch32_exp_superposed_task_arithmetic_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${scaling_factor}_${rank}.json
# done


# export CUDA_VISIBLE_DEVICES=0
# mode=full_matrix_svd
# # target_layer="[mlp_w,attn_w]"
# target_layer="[mlp_w]"
# rank=2
# debug=0

# # for scaling_factor in 0.1 0.3 0.5 0.7 0.9 1.1
# for scaling_factor in 0.5 0.7 0.3 0.9 1.1 0.1
# do
#     fusion_bench \
#         method=superposed_task_arithmetic \
#             method.scaling_factor=$scaling_factor \
#             method.mode=$mode \
#             method.target_layer=$target_layer \
#             method.rank=$rank \
#             method.debug=$debug \
#         modelpool=clip-vit-base-patch32_TA8 \
#         taskpool=clip-vit-classification_TA8 \
#         save_report=outputs/fusionbench/clip-vit-base-patch32_exp_superposed_task_arithmetic_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${scaling_factor}_${rank}.json
# done




# Superposed Model Soup

# export CUDA_VISIBLE_DEVICES=0
# # mode=random_binary_diagonal_matrix
# # mode=random_rotation_matrix
# mode=identity_matrix
# # diff_across_layers=True
# diff_across_layers=False
# # target_layer="[mlp_w,attn_w]"
# target_layer="[mlp_w]"
# shift_layers=0
# debug=2
# absorber=None
# ms_mode=average

# # for random_seed in 42 43 44 45 46
# # for random_seed in 43 44 45 46
# for random_seed in 42
# do
#     fusion_bench \
#         method=superposed_model_soup \
#             method.ms_mode=$ms_mode \
#             method.absorber=$absorber \
#             method.mode=$mode \
#             method.target_layer=$target_layer \
#             method.random_seed=$random_seed \
#             method.different_across_layers=$diff_across_layers \
#             method.shift_layers=$shift_layers \
#             method.debug=$debug \
#         modelpool=clip-vit-base-patch32_TA8 \
#         taskpool=clip-vit-classification_TA8 \
#         save_report=outputs/fusionbench/clip-vit-base-patch32_exp_superposed_model_soup_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${diff_across_layers}_${ms_mode}_${absorber}_${random_seed}_${shift_layers}.json
# done


# export CUDA_VISIBLE_DEVICES=0
# mode=full_matrix_svd
# target_layer="[mlp_w,attn_w]"
# # target_layer="[mlp_w]"

# joint_matrix_mode=nop_hstack
# rank=1.0
# # rank=0.5
# # rank=0.05
# # rank=0.01
# # rank=0.2
# # joint_matrix_mode=flatten_hstack
# # rank=2
# debug=0

# fusion_bench \
#     method=superposed_model_soup \
#         method.mode=$mode \
#         method.target_layer=$target_layer \
#         method.rank=$rank \
#         method.joint_matrix_mode=$joint_matrix_mode \
#         method.debug=$debug \
#     modelpool=clip-vit-base-patch32_TA8 \
#     taskpool=clip-vit-classification_TA8 \
#     save_report=outputs/fusionbench/clip-vit-base-patch32_exp_superposed_model_soup_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${rank}_${joint_matrix_mode}.json


# export CUDA_VISIBLE_DEVICES=0
# mode=random_binary_diagonal_matrix
# diff_across_layers=True
# # diff_across_layers=False
# # target_layer="[mlp_w,attn_w]"
# target_layer="[mlp_w]"
# shift_layers=0
# absorber=average
# absorber_mode=manual_absorption
# debug=0

# # for random_seed in 42 43 44 45 46
# # for random_seed in 43 44 45 46
# for random_seed in 42
# do
#     fusion_bench \
#         method=superposed_model_soup \
#             method.mode=$mode \
#             method.target_layer=$target_layer \
#             method.random_seed=$random_seed \
#             method.different_across_layers=$diff_across_layers \
#             method.shift_layers=$shift_layers \
#             method.absorber=$absorber \
#             method.absorber_mode=$absorber_mode \
#             method.debug=$debug \
#         modelpool=clip-vit-base-patch32_TA8 \
#         taskpool=clip-vit-classification_TA8 \
#         save_report=outputs/fusionbench/clip-vit-base-patch32_exp_superposed_model_soup_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${diff_across_layers}_${absorber}_${absorber_mode}_${random_seed}_${shift_layers}.json
# done



# export CUDA_VISIBLE_DEVICES=0
# mode=manual_absorption
# # target_layer="[mlp_w,attn_w]"
# target_layer="[mlp_w]"
# shift_layers=0
# # absorber=average
# absorber=pretrained
# debug=0

# fusion_bench \
#     method=superposed_model_soup \
#         method.mode=$mode \
#         method.target_layer=$target_layer \
#         method.shift_layers=$shift_layers \
#         method.absorber=$absorber \
#         method.debug=$debug \
#     modelpool=clip-vit-base-patch32_TA8 \
#     taskpool=clip-vit-classification_TA8 \
#     save_report=outputs/fusionbench/clip-vit-base-patch32_exp_superposed_model_soup_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${absorber}_${shift_layers}.json


# # Task Arithmetic
# fusion_bench \
#     method=task_arithmetic \
#         method.scaling_factor=0.3 \
#     modelpool=clip-vit-base-patch32_TA8 \
#     taskpool=clip-vit-classification_TA8 \
#     save_report=outputs/clip-vit-base-patch32_exp_task_arithmetic.json
