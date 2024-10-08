# export HF_HOME=/scratch/hz477/hf
# export CUDA_VISIBLE_DEVICES=0
# export PYTHONWARNINGS="ignore"
# debug=0
# # debug=2
# split="test"
# # split="val"

# # for random_seed in 45
# for random_seed in 42
# # for random_seed in 42 43 44
# do
#     # for mode in random_binary_diagonal_matrix identity_matrix
#     # for mode in random_binary_diagonal_matrix
#     for mode in identity_matrix
#     do
#         for dropout_rate in 1
#         do
#             # for scaling_factor in 0.1 0.2 0.3 0.4 0.5
#             # for scaling_factor in 0.6 0.7 0.8 0.9 1.0
#             for scaling_factor in 0.2
#             # for scaling_factor in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0
#             # for scaling_factor in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 1.1 1.2 1.3 1.4 1.5
#             # for scaling_factor in 0.2 0.4 0.6 0.8 1.0 1.2
#             # for scaling_factor in 0.7 0.9 1.1
#             do
#                 for diff_across_layers in False
#                 # for diff_across_layers in True
#                 do
#                     for target_layer in "[all]"
#                     do
#                         # for shift_layers in -1
#                         for shift_layers in 0
#                         do
#                             fusion_bench \
#                                 method=superposed_task_arithmetic \
#                                     method.scaling_factor=$scaling_factor \
#                                     method.mode=$mode \
#                                     method.target_layer=$target_layer \
#                                     method.random_seed=$random_seed \
#                                     method.different_across_layers=$diff_across_layers \
#                                     method.shift_layers=$shift_layers \
#                                     method.debug=$debug \
#                                     method.dropout_rate=$dropout_rate \
#                                     method.verbose=0 \
#                                 modelpool=clip-vit-large-patch14_TA8 \
#                                 taskpool=clip-vit-classification_TA8_${split} \
#                                     taskpool.clip_model=openai/clip-vit-large-patch14 \
#                                 save_report=outputs/fusionbench_${split}/clip-vit-large-patch14_exp_superposed_task_arithmetic_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${diff_across_layers}_${scaling_factor}_${dropout_rate}_${random_seed}_${shift_layers}.json
#                         done
#                     done
#                 done
#             done
#         done
#     done
# done




# export HF_HOME=/scratch/hz477/hf
# export CUDA_VISIBLE_DEVICES=0
# export PYTHONWARNINGS="ignore"
# debug=0
# # debug=2
# absorber=None
# split="test"
# # split="val"

# # for random_seed in 45
# # for random_seed in 42
# for random_seed in 42 43 44
# do
#     # for mode in random_binary_diagonal_matrix identity_matrix
#     for mode in random_binary_diagonal_matrix
#     # for mode in identity_matrix
#     do
#         for dropout_rate in 1
#         do
#             for diff_across_layers in False
#             # for diff_across_layers in True
#             do
#                 for target_layer in "[all]"
#                 do
#                     # for shift_layers in -1 0
#                     # for shift_layers in -1
#                     for shift_layers in 0
#                     do
#                         for ms_mode in original
#                         do
#                             fusion_bench \
#                                 method=superposed_model_soup \
#                                     method.ms_mode=$ms_mode \
#                                     method.absorber=$absorber \
#                                     method.mode=$mode \
#                                     method.target_layer=$target_layer \
#                                     method.random_seed=$random_seed \
#                                     method.different_across_layers=$diff_across_layers \
#                                     method.shift_layers=$shift_layers \
#                                     method.debug=$debug \
#                                     method.dropout_rate=$dropout_rate \
#                                     method.verbose=0 \
#                                 modelpool=clip-vit-large-patch14_TA8 \
#                                 taskpool=clip-vit-classification_TA8_${split} \
#                                     taskpool.clip_model=openai/clip-vit-large-patch14 \
#                                 save_report=outputs/fusionbench_${split}/clip-vit-large-patch14_exp_superposed_model_soup_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${diff_across_layers}_${ms_mode}_${absorber}_${dropout_rate}_${random_seed}_${shift_layers}.json
#                         done
#                     done
#                 done
#             done
#         done
#     done
# done



export HF_HOME=/scratch/hz477/hf
export CUDA_VISIBLE_DEVICES=0
export PYTHONWARNINGS="ignore"
split="test"
# split="val"

# evaluate singlue fine-tuned models
for task in sun397 stanford-cars resisc45 eurosat
# for task in svhn gtsrb mnist dtd
do
    fusion_bench method=dummy \
        modelpool=clip-vit-large-patch14_individual \
            modelpool.models.0.path=tanganke/clip-vit-large-patch14_${task} \
        taskpool=clip-vit-classification_TA8_${split} \
            taskpool.clip_model=openai/clip-vit-large-patch14 \
        save_report="outputs/fusionbench_${split}/ViT-L-14/single-task/clip-vit-large-patch14_${task}.json"
done