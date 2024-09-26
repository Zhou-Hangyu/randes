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
shift_layers=0
debug=2

# for random_seed in 42 43 44 45 46
# for random_seed in 43 44 45 46
for random_seed in 42
do
    # for scaling_factor in 0.1 0.3 0.5 0.7 0.9 1.1
    # for scaling_factor in 0.5 0.7 0.3 0.9 0.1 1.1
    # for scaling_factor in 1.0 1.2 1.3 1.4
    # for scaling_factor in 0.3
    for scaling_factor in 1.1 0.9 1.2
    do
        fusion_bench \
            method=superposed_task_arithmetic \
                method.scaling_factor=$scaling_factor \
                method.mode=$mode \
                method.target_layer=$target_layer \
                method.random_seed=$random_seed \
                method.different_across_layers=$diff_across_layers \
                method.shift_layers=$shift_layers \
                method.debug=$debug \
            modelpool=flan-t5-base_glue \
            taskpool=flan-t5_glue_text_generation \
            save_report=outputs/fusionbench/flan-t5_exp_superposed_task_arithmetic_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${diff_across_layers}_${scaling_factor}_${random_seed}_${shift_layers}.json
    done
done


# export CUDA_VISIBLE_DEVICES=0
# mode=columnwise_svd
# # target_layer="[mlp_w,attn_w]"
# target_layer="[mlp_w]"
# rank=2
# debug=0

# # for scaling_factor in 0.1 0.3 0.5 0.7 0.9 1.1
# for scaling_factor in 0.5 0.7 0.3 0.9 0.1 1.1
# # for scaling_factor in 0.3
# do
#     fusion_bench \
#         method=superposed_task_arithmetic \
#             method.scaling_factor=$scaling_factor \
#             method.mode=$mode \
#             method.target_layer=$target_layer \
#             method.rank=$rank \
#             method.debug=$debug \
#         modelpool=flan-t5-base_glue \
#         taskpool=flan-t5_glue_text_generation \
#         save_report=outputs/fusionbench/flan-t5_exp_superposed_task_arithmetic_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${scaling_factor}_${rank}.json
# done


# export CUDA_VISIBLE_DEVICES=0
# mode=full_matrix_svd
# target_layer="[mlp_w,attn_w]"
# # target_layer="[mlp_w]"

# joint_matrix_mode=nop_hstack
# # rank=0.2-0.2
# # rank=0.4
# # rank=0.5
# # rank=0.05
# rank=0.2
# # joint_matrix_mode=flatten_hstack
# # rank=1
# # random_components=True
# random_components=False
# debug=1

# # for scaling_factor in 0.1 0.3 0.5 0.7 0.9 1.1
# # for scaling_factor in 0.5 0.7 0.3 0.9 1.1 0.1
# for scaling_factor in 1.1 0.3
# # for scaling_factor in 0.3
# do
#     fusion_bench \
#         method=superposed_task_arithmetic \
#             method.scaling_factor=$scaling_factor \
#             method.mode=$mode \
#             method.target_layer=$target_layer \
#             method.rank=$rank \
#             method.random_components=$random_components \
#             method.joint_matrix_mode=$joint_matrix_mode \
#             method.debug=$debug \
#         modelpool=flan-t5-base_glue \
#         taskpool=flan-t5_glue_text_generation \
#         save_report=outputs/fusionbench/flan-t5_exp_superposed_task_arithmetic_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${scaling_factor}_${rank}_${random_components}_${joint_matrix_mode}.json
# done


# export CUDA_VISIBLE_DEVICES=0
# # mode=manual_absorption
# mode=optimal_absorption
# # target_layer="[mlp_w,attn_w]"
# target_layer="[mlp_w]"
# shift_layers=0
# absorber=average
# # absorber=pretrained
# debug=0

# fusion_bench \
#     method=superposed_model_soup \
#         method.mode=$mode \
#         method.target_layer=$target_layer \
#         method.shift_layers=$shift_layers \
#         method.absorber=$absorber \
#         method.debug=$debug \
#     modelpool=flan-t5-base_glue \
#     taskpool=flan-t5_glue_text_generation \
#     save_report=outputs/fusionbench/flan-t5_exp_superposed_model_soup_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${absorber}_${shift_layers}.json









# Superposed Model Soup


# export CUDA_VISIBLE_DEVICES=0
# mode=random_binary_diagonal_matrix
# # mode=random_rotation_matrix
# # mode=identity_matrix
# diff_across_layers=True
# # diff_across_layers=False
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
#         modelpool=flan-t5-base_glue \
#         taskpool=flan-t5_glue_text_generation \
#         save_report=outputs/fusionbench/flan-t5_exp_superposed_model_soup_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${diff_across_layers}_${ms_mode}_${absorber}_${random_seed}_${shift_layers}.json
# done



# export CUDA_VISIBLE_DEVICES=0
# mode=full_matrix_svd
# target_layer="[mlp_w,attn_w]"
# # target_layer="[mlp_w]"

# joint_matrix_mode=nop_hstack
# rank=0.2-0.2
# # rank=0.4
# # rank=1.0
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
#     modelpool=flan-t5-base_glue \
#     taskpool=flan-t5_glue_text_generation \
#     save_report=outputs/fusionbench/flan-t5_exp_superposed_model_soup_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${rank}_${joint_matrix_mode}.json


# export CUDA_VISIBLE_DEVICES=0
# mode=random_binary_diagonal_matrix
# # mode=random_rotation_matrix
# diff_across_layers=True
# # diff_across_layers=False
# # target_layer="[mlp_w,attn_w]"
# target_layer="[mlp_w]"
# shift_layers=2
# debug=2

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
#             method.debug=$debug \
#         modelpool=flan-t5-base_glue \
#         taskpool=flan-t5_glue_text_generation \
#         save_report=outputs/fusionbench/flan-t5_exp_superposed_model_soup_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${diff_across_layers}_${random_seed}_${shift_layers}.json
# done



# # Task Arithmetic
# scaling_factor=0.3
# fusion_bench \
#     method=task_arithmetic \
#         method.scaling_factor=$scaling_factor \
#     modelpool=flan-t5-base_glue \
#     taskpool=flan-t5_glue_text_generation \
#     save_report=outputs/fusionbench/flan-t5_exp_task_arithmetic_${scaling_factor}.json

# # Adamerging
# mode=clip_task_wise_adamerging

# fusion_bench \
#   method=adamerging \
#     method.name=$mode \
#   modelpool=gpt-2_glue \
#     taskpool=gpt-2_glue \
#     save_report=outputs/fusionbench/gpt2_exp_adamerging_${mode}.json