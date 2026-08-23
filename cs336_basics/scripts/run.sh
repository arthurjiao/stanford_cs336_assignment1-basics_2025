uv run cs336_basics/scripts/train_bpe.py \
    --experiment_name train_bpe --vocab_size 10000 \
     --input_path data/TinyStories-valid.txt --special_tokens "<|endoftext|>" \
     --output_path data/ --output_name tinystory_valid_token_data.pt
uv run cs336_basics/scripts/trainner.py \
        --train_data_path data/tinystory_train_token_data.pt \
        --val_data_path data/tinystory_valid_token_data.pt \
        --checkpoint_path data/checkpoint.pt \
        --context_length=256 \
        --vocab_size=10000 \
        --d_model=512 \
        --d_ff=1344 \
        --attn_pdrop=0.0 \
        --resid_pdrop=0.0 \
        --num_layers=4 \
        --num_heads=16 \
        --lr_max=0.001 \
        --total_iters=10000 \
        --theta=10000 \
