export HF_HOME=/scratch/hz477/hf
export CUDA_VISIBLE_DEVICES=0
export PYTHONWARNINGS="ignore"
# debug=1
debug=2
split="test"

# for random_seed in 45
# for random_seed in 44
for random_seed in 42 43 44
do
    for mode in random_binary_diagonal_matrix
    # for mode in identity_matrix
    do
        for dropout_rate in 1
        do
            for scaling_factor in 0.8
            # for scaling_factor in 0.2 0.4 0.6 0.8 1.0 1.2
            # for scaling_factor in 0.7 0.9 1.1
            do
                for diff_across_layers in False
                # for diff_across_layers in True
                do
                    for target_layer in "[all]"
                    do
                        for shift_layers in -1 0
                        # for shift_layers in 0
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
                                    method.dropout_rate=$dropout_rate \
                                    method.verbose=0 \
                                modelpool=clip-vit-base-patch32_TA8 \
                                taskpool=clip-vit-classification_TA8 \
                                save_report=outputs/fusionbench_${split}/clip-vit-base-patch32_exp_superposed_task_arithmetic_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${diff_across_layers}_${scaling_factor}_${dropout_rate}_${random_seed}_${shift_layers}.json
                        done
                    done
                done
            done
        done
    done
done






# export HF_HOME=/scratch/hz477/hf
# export CUDA_VISIBLE_DEVICES=0
# export PYTHONWARNINGS="ignore"
# debug=2
# absorber=None

# # for random_seed in 45
# for random_seed in 42 43 44
# do
#     for mode in random_binary_diagonal_matrix
#     do
#         for dropout_rate in 1
#         do
#             for diff_across_layers in False
#             # for diff_across_layers in True
#             do
#                 for target_layer in "[all]"
#                 do
#                     for shift_layers in 0 -1
#                     do
#                         for ms_mode in average original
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
#                                 modelpool=clip-vit-base-patch32_TA8 \
#                                 taskpool=clip-vit-classification_TA8 \
#                                 save_report=outputs/fusionbench/clip-vit-base-patch32_exp_superposed_model_soup_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${diff_across_layers}_${ms_mode}_${absorber}_${dropout_rate}_${random_seed}_${shift_layers}.json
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
# debug=2
# absorber=None

# for random_seed in 45
# # for random_seed in 42 43 44
# do
#     for mode in identity_matrix
#     do
#         for diff_across_layers in False
#         do
#             for target_layer in "[mlp_w]"
#             do
#                 for shift_layers in 0 1 2 -1
#                 do
#                     for ms_mode in average original
#                     do
#                         fusion_bench \
#                             method=superposed_model_soup \
#                                 method.ms_mode=$ms_mode \
#                                 method.absorber=$absorber \
#                                 method.mode=$mode \
#                                 method.target_layer=$target_layer \
#                                 method.random_seed=$random_seed \
#                                 method.different_across_layers=$diff_across_layers \
#                                 method.shift_layers=$shift_layers \
#                                 method.debug=$debug \
#                             modelpool=clip-vit-base-patch32_TA8 \
#                             taskpool=clip-vit-classification_TA8 \
#                             save_report=outputs/fusionbench/clip-vit-base-patch32_exp_superposed_model_soup_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${diff_across_layers}_${ms_mode}_${absorber}_${random_seed}_${shift_layers}.json
#                     done
#                 done
#             done
#         done
#     done
# done