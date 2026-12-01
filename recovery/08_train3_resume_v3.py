# 08 train3 save_safetensors引数エラー専用。本人が同じColabセッションで実行する。
# %run -i "/content/drive/MyDrive/LLM講座最終コンペ_work/08_train3_resume_v3.py"
required = ("model", "TRAIN_CONFIG", "TRAIN_DIR", "BASELINE_REPORT", "TRAIN_CASES", "VALID_CASES",
            "tokenizer", "CACHE_FINGERPRINT", "BASE_REVISION", "TARGET_MODULES",
            "CompletionTrainer", "CompletionDataset", "collate_one", "save_json", "fingerprint")
missing = [name for name in required if name not in globals()]
if missing:
    raise RuntimeError("元のtrain3の変数がありません。修正版08 v3で環境を用意しtrain1から再開してください")
from transformers import TrainingArguments
from peft import PeftModel
import json
if not isinstance(model, PeftModel):
    raise RuntimeError("LoRA設定済みのモデルがありません。修正版08 v3で再開してください")
if (TRAIN_DIR / "training_finished.json").exists():
    raise RuntimeError("学習完了ファイルが既にあります。再学習せずtrain4へ進んでください")
if "trainer" in globals():
    raise RuntimeError("Trainerが既に存在します。この復旧は引数エラー直後専用です。再起動後は修正版08 v3を使ってください")
expected_validation_key = fingerprint({"data": CACHE_FINGERPRINT, "tag": "base", "weights": BASE_REVISION})
if (BASELINE_REPORT.get("fingerprint") != expected_validation_key or
        BASELINE_REPORT.get("n") != len(VALID_CASES)):
    raise RuntimeError("元モデルの検証結果と現在の学習設定が一致しません")
print("[train3 fix] v3: 完了した元モデル検証と読み込み済みLoRAモデルを再利用します", flush=True)
checkpoint_dir = TRAIN_DIR / "checkpoints"
arguments = TrainingArguments(
    output_dir=str(checkpoint_dir), per_device_train_batch_size=1, per_device_eval_batch_size=1,
    gradient_accumulation_steps=TRAIN_CONFIG["gradient_accumulation_steps"],
    num_train_epochs=1.0, max_steps=TRAIN_CONFIG["max_steps"],
    learning_rate=TRAIN_CONFIG["learning_rate"], warmup_steps=0.05, lr_scheduler_type="cosine",
    weight_decay=0.01, max_grad_norm=1.0, fp16=True, bf16=False,
    gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=10, save_strategy="steps", save_steps=25, save_total_limit=2,
    eval_strategy="no", report_to="none", seed=TRAIN_CONFIG["seed"],
    remove_unused_columns=False, label_names=["labels"], dataloader_num_workers=0,
    optim="adamw_torch",
)
trainer = CompletionTrainer(model=model, args=arguments, train_dataset=CompletionDataset(TRAIN_CASES),
                            data_collator=collate_one, processing_class=tokenizer)
trainer.model_accepts_loss_kwargs = False
last_checkpoint = None
if checkpoint_dir.exists():
    complete = []
    for checkpoint in checkpoint_dir.glob("checkpoint-*"):
        required = ["adapter_model.safetensors", "adapter_config.json", "trainer_state.json",
                    "optimizer.pt", "scheduler.pt", "rng_state.pth"]
        if all((checkpoint / name).is_file() and (checkpoint / name).stat().st_size > 0 for name in required):
            try:
                step = int(json.loads((checkpoint / "trainer_state.json").read_text())["global_step"])
                complete.append((step, str(checkpoint)))
            except (ValueError, KeyError, json.JSONDecodeError):
                continue
    if complete:
        last_checkpoint = max(complete)[1]
print("[training]", "チェックポイントから再開" if last_checkpoint else "追加学習を開始", flush=True)
trainer.train(resume_from_checkpoint=last_checkpoint)
adapter_dir = TRAIN_DIR / "adapter"
trainer.save_model(str(adapter_dir))
trainer.save_state()
save_json(TRAIN_DIR / "training_finished.json", {"fingerprint": CACHE_FINGERPRINT,
                                                "global_step": trainer.state.global_step})
print("[training] 完了。続けて次のセルで元の重みに統合・検証します。")
