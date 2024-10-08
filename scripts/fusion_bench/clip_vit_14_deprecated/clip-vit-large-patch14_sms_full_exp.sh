export HF_HOME=/scratch/hz477/hf
export CUDA_VISIBLE_DEVICES=0
export PYTHONWARNINGS="ignore"
debug=2
absorber=None

for random_seed in 42 43 44
# for random_seed in 45 46
do
    for mode in random_binary_diagonal_matrix
    do
        for dropout_rate in 1
        do
            for diff_across_layers in False
            # for diff_across_layers in True
            do
                for target_layer in "[all]"
                do
                    for shift_layers in 0 -1
                    do
                        for ms_mode in average original
                        do
                            fusion_bench \
                                    method.scaling_factor=$scaling_factor \
                                    method.mode=$mode \
                                    method.target_layer=$target_layer \
                                    method.random_seed=$random_seed \
                                    method.different_across_layers=$diff_across_layers \
                                    method.shift_layers=$shift_layers \
                                    method.debug=$debug \
                                    method.dropout_rate=$dropout_rate \
                                    method.verbose=0 \
                                modelpool=clip-vit-large-patch14_TA8 \
                                taskpool=clip-vit-classification_TA8 \
                                    taskpool.clip_model=openai/clip-vit-large-patch14 \
                                save_report=outputs/fusionbench/clip-vit-large-patch14_exp_superposed_model_soup_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${diff_across_layers}_${ms_mode}_${absorber}_${dropout_rate}_${random_seed}_${shift_layers}.json
                        done
                    done
                done
            done
        done
    done
done


for random_seed in 42
do
    for mode in identity_matrix
    do
        for diff_across_layers in False
        do
            for target_layer in "[mlp_w]"
            do
                for shift_layers in 0 1 2 -1
                do
                    for ms_mode in average original
                    do
                        fusion_bench \
                            method=superposed_model_soup \
                                method.scaling_factor=$scaling_factor \
                                method.mode=$mode \
                                method.target_layer=$target_layer \
                                method.random_seed=$random_seed \
                                method.different_across_layers=$diff_across_layers \
                                method.shift_layers=$shift_layers \
                                method.debug=$debug \
                                method.dropout_rate=$dropout_rate \
                                method.verbose=0 \
                            modelpool=clip-vit-large-patch14_TA8 \
                            taskpool=clip-vit-classification_TA8 \
                                taskpool.clip_model=openai/clip-vit-large-patch14 \
                            save_report=outputs/fusionbench/clip-vit-large-patch14_exp_superposed_model_soup_${mode}_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${diff_across_layers}_${ms_mode}_${absorber}_${random_seed}_${shift_layers}.json
                    done
                done
            done
        done
    done
done