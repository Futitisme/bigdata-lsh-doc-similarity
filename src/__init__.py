"""Document similarity detector (Spark + MinHash + LSH).

Person 1 owns: config, Spark session, ingestion, preprocessing, pipeline
orchestration, I/O management, performance metrics, dataset building.

Person 2 owns: everything under ``src.algorithm`` (k-shingling, MinHash,
LSH banding, candidate-pair logic, exact Jaccard verification, experiments).
"""
