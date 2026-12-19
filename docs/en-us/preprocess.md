# V3 corpus construction

Run these commands from PhonoP2C. [preprocess](../../config/preprocess/pretrain_v3.yaml) controls input paths, grouping, splits, thresholds and evaluation quotas. [dataset](../../config/dataset/pretrain_v3.yaml) controls the output directory, vocabularies, online sampling, retrieval and shuffle. Both default to pretrain_v3.

```sh
pixi run python main.py task=preprocess --cfg job --resolve
pixi run python main.py task=preprocess
pixi run python main.py task=dict_statistics
pixi run python main.py task=dict_prune
```

Preview the resolved configuration first. Use an empty dataset.dataset_dir and the same location for all three tasks. Prepare the reference dict.csv with task=dict_preprocess if needed. The two dictionary tasks are optional without term attention. Reduce task.sampling.num_samples below the training pool size for small runs. The default is ten million distinct training rows. Pruning removes terms with at least 100 exposures and a match rate below 0.001.

LCCC and MMC conversations, Zhihu question-answer pairs and IC2 Chinese High documents are the units for splitting. IC2 sampling targets 1.2 million documents across industries before cleaning. Set preprocess.sources.IC2.documents=null for all documents. Exact deduplication and MinHash candidates verified by Jaccard similarity use temporary SQLite storage. Each cluster contributes one representative. Hash splits target 98% training, 1.5% development, 0.5% sealed test. Utterances are segmented separately.

Reserve terms from disjoint evaluation groups before cutting training records. Exclude entire training groups containing reserved terms. OOV candidates default to jieba nouns absent from the original dictionary. Replace preprocess.external_terms with a reviewed one-term-per-line list or disable it with null. Only training data contributes to frequency.json. Evaluation uses fixed clean pronunciations, abbreviated variants, gold spans, reference dictionary buckets and Beam IDs. Check report.json for unfilled quotas, reserved.json for held-out words and sha256.json for input hashes.

The train, val and test trees contain memory-mapped Arrow IPC shards and local indexes. Aligned training pinyin IDs are shifted by one, with zero for context-only positions. Training targets up to 32 characters. The four source weights are shares of predicted characters. The sampler rotates without replacement and rebalances each window of 32 global batches. Keep worker count and distributed topology unchanged when resuming. Training reads only the development suites, with independent metrics for General, Retrieval and Generalization. Paired evaluation compares real retrieval to dummy-only memory on the same inputs. Use task.full_beam=true to decode all development samples.
