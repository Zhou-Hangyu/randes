export HF_HOME=/scratch/hz477/hf
export CUDA_VISIBLE_DEVICES=0
export PYTHONWARNINGS="ignore"
debug=0
# debug=2
# split="test"
split="val"


for tall_mask_lambda in 0.2 0.3 0.4 0.5 0.6
do
    for target_layer in "[all]"
    do
        fusion_bench \
            method=tall_mask \
                method.tall_mask_lambda=$tall_mask_lambda \
                method.target_layer=$target_layer \
                method.debug=$debug \
                method.verbose=0 \
            modelpool=clip-vit-base-patch32_TA8 \
            taskpool=clip-vit-classification_TA8_${split} \
            save_report=outputs/fusionbench_${split}/clip-vit-base-patch32_exp_tall_mask_$(echo $target_layer | tr -d '[]' | tr ',' '_')_${tall_mask_lambda}.json
    done
done