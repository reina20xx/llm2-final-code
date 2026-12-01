# 08 train2 prefixエラー専用の復旧セル。本人がエラーの出た同じColabで実行する。
# 新しいコードセルに次の1行を貼って実行：
# %run -i "/content/drive/MyDrive/LLM講座最終コンペ_work/08_train2_resume_v2.py"
# ランタイムが消えた場合は 08_train_rag_sft_v2.ipynb のtrain1以降から再開する。
required = ("tokenizer", "TRAIN_CONFIG", "SOURCE_LOCK", "ANSWER_PROMPT_SHA256",
            "prepared_path", "fingerprint", "save_json", "norm", "answer_prompt",
            "BASE_MODEL", "BASE_REVISION", "BASE_DIR", "TRAIN_DIR")
missing = [name for name in required if name not in globals()]
if missing:
    raise RuntimeError("元のColabの変数がありません。修正版08 v2で環境を用意しtrain1から再開してください")
if (BASE_MODEL != "Qwen/Qwen3.5-0.8B" or
        BASE_REVISION != "2fc06364715b967f1860aea9cf38778875588b17"):
    raise RuntimeError("08の指定モデル・revisionと一致しません")
if not prepared_path.exists():
    required = ("prepare_split", "positives_for", "rows_train", "rows_valid", "title_ids",
                "bm25", "_handles", "get_chunks", "heldout_titles")
    missing = [name for name in required if name not in globals()]
    if missing or globals().get("bm25") is None:
        raise RuntimeError("作成済みの索引がありません。修正版08 v2でtrain1から再開してください")
import collections, gc, hashlib, json, random
print("[train2 fix] v2: トークンIDの戻り値を明示指定しました", flush=True)

CACHE_FINGERPRINT = fingerprint({"config": TRAIN_CONFIG, "sources": SOURCE_LOCK,
                                 "prompt_source_sha256": ANSWER_PROMPT_SHA256,
                                 "token_encoding": "explicit_flat_ids_v2"})

def prompt_ids(question, contexts):
    # Transformers 5.3 defaults to a BatchEncoding dictionary, not a list of IDs.
    ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": answer_prompt(question, contexts)}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False,
    )
    if not isinstance(ids, list) or not ids or any(not isinstance(token, int) for token in ids):
        raise RuntimeError("推論プロンプトのトークンIDが整数の一次元リストではありません")
    return ids

def encode_case(row, positives, candidates):
    # All input contexts remain original corpus title/text/chunk_id.
    gold_ids = {c["chunk_id"] for c in positives}
    direct = [c for c in reversed(positives) if norm(row["answer"]) in norm(c["title"] + c["text"])]
    if not direct:
        return None
    target_id = direct[0]["chunk_id"]
    contexts = list(positives)
    for c in candidates:
        if c["chunk_id"] not in {v["chunk_id"] for v in contexts}:
            contexts.append(c)
        if len(contexts) >= TRAIN_CONFIG["context_top_k"]:
            break
    rng = random.Random(int(hashlib.sha256((row["dataset"] + row["id"]).encode()).hexdigest()[:16], 16))
    rng.shuffle(contexts)
    answer = json.dumps({"answer": row["answer"], "chunk_id": target_id}, ensure_ascii=False)
    while True:
        user_text = answer_prompt(row["question"], contexts)
        prefix = prompt_ids(row["question"], contexts)
        full = tokenizer.apply_chat_template(
            [{"role": "user", "content": user_text}, {"role": "assistant", "content": answer}],
            tokenize=True, add_generation_prompt=False, enable_thinking=False, return_dict=False,
        )
        if not isinstance(full, list) or any(not isinstance(token, int) for token in full):
            raise RuntimeError("学習用のトークンIDが整数の一次元リストではありません")
        if full[:len(prefix)] != prefix:
            raise RuntimeError("学習時と推論時のchat templateのprefixが一致しません")
        if len(full) <= TRAIN_CONFIG["max_length"]:
            break
        removable = [i for i, c in enumerate(contexts) if c["chunk_id"] not in gold_ids]
        if not removable:
            return None
        contexts.pop(removable[-1])  # Drop whole distractors; never truncate the gold answer.
    if len(full) <= len(prefix):
        return None
    article_keys = sorted(set(norm(t) for t in row["titles"]))
    group = fingerprint(article_keys)
    return {"id": row["dataset"] + ":" + row["id"], "dataset": row["dataset"], "group": group,
            "article_keys": article_keys,
            "question_hash": hashlib.sha256(norm(row["question"]).encode()).hexdigest(),
            "input_ids": full[:-1], "labels": [-100] * (len(prefix) - 1) + full[len(prefix):],
            "prompt_ids": prefix, "answers": row["answers"], "gold_ids": sorted(gold_ids),
            "context_ids": [c["chunk_id"] for c in contexts]}

if prepared_path.exists():
    prepared = json.loads(prepared_path.read_text())
    if prepared["fingerprint"] != CACHE_FINGERPRINT:
        raise RuntimeError("学習データのキャッシュと修正版の設定が一致しません")
else:
    train_cases, train_counts = prepare_split(rows_train, TRAIN_CONFIG["train_limits"], "train")
    valid_cases, valid_counts = prepare_split(rows_valid, TRAIN_CONFIG["valid_limits"], "validation")
    if {c["question_hash"] for c in train_cases} & {c["question_hash"] for c in valid_cases}:
        raise RuntimeError("学習用と検証用の質問が重複しています")
    # Group connected articles, including cross-dataset and multi-hop overlaps, for paired bootstrap.
    parent = {title: title for c in valid_cases for title in c["article_keys"]}
    def root(title):
        while parent[title] != title:
            parent[title] = parent[parent[title]]
            title = parent[title]
        return title
    for case in valid_cases:
        titles = case["article_keys"]
        for title in titles[1:]:
            parent[root(title)] = root(titles[0])
    for case in valid_cases:
        case["group"] = fingerprint(root(case["article_keys"][0]))
    prepared = {"fingerprint": CACHE_FINGERPRINT, "train": train_cases, "valid": valid_cases,
                "counts": {"train": train_counts, "valid": valid_counts},
                "validation_kind": "oracle-support answer-only proxy; not official score or end-to-end retrieval"}
    save_json(prepared_path, prepared)
    for handle in _handles.values():
        handle.close()
    bm25 = None
    del title_ids, rows_train, rows_valid, train_cases, valid_cases
    gc.collect()

TRAIN_CASES, VALID_CASES = prepared["train"], prepared["valid"]
print("[train data] 件数:", prepared["counts"])
print("[train data] 検証は正解根拠を含めた回答能力の比較です。公式スコアとは異なります。")
if len(TRAIN_CASES) < 200 or len(VALID_CASES) < 40:
    raise RuntimeError("対応付けできた学習・検証データが少ないため停止しました。上の件数だけ共有してください")

print("[train2 fix] データ準備完了。元のtrain2は再実行せず、次のtrain3へ進んでください。")
