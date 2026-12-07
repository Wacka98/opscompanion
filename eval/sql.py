"""SQL over every eval sweep (DuckDB, no server).

Views:
  runs    one row per question run: sweep, id, shape, mode, run, completed, input_tokens
  judge   one row per judged turn:  sweep, id, shape, mode, turn, faithfulness, answer_relevancy, contextual_relevancy
  sweeps  one row per sweep config: sweep, git_commit, git_dirty, data_sha256, model, switches (JSON)

Usage:
  python eval/sql.py                      # standard report
  python eval/sql.py "SELECT ... FROM runs"
"""
import sys
from pathlib import Path

import duckdb

R = Path(__file__).resolve().parent / "results"
SWEEP = r"""coalesce(nullif(regexp_extract(filename, '\d{8}_\d{6}_(.+)\.(?:jsonl|config\.json)$', 1), ''),
                      regexp_extract(filename, '(\d{8}_\d{6})', 1))"""
BIG = "maximum_object_size=200000000"
con = duckdb.connect()

con.execute(f"""CREATE VIEW runs AS
    SELECT {SWEEP} AS sweep, filename, id, shape,
           CASE WHEN thinking THEN 'on' ELSE 'off' END AS mode, run, completed, input_tokens
    FROM read_json('{R}/v2_*.jsonl', filename=true, {BIG}, format='newline_delimited',
                   columns={{'id': 'VARCHAR', 'shape': 'VARCHAR', 'thinking': 'BOOLEAN', 'run': 'INTEGER',
                             'completed': 'BOOLEAN', 'input_tokens': 'BIGINT'}})""")

con.execute(f"""CREATE VIEW judge AS
    SELECT {SWEEP} AS sweep, filename, id, shape,
           CASE WHEN thinking THEN 'on' ELSE 'off' END AS mode, turn,
           faithfulness, answer_relevancy, contextual_relevancy
    FROM read_json('{R}/deepeval_scores_v2_*.jsonl', filename=true, {BIG}, format='newline_delimited',
                   columns={{'id': 'VARCHAR', 'shape': 'VARCHAR', 'thinking': 'BOOLEAN', 'turn': 'INTEGER',
                             'faithfulness': 'DOUBLE', 'answer_relevancy': 'DOUBLE',
                             'contextual_relevancy': 'DOUBLE'}})""")

con.execute(f"""CREATE VIEW sweeps AS
    SELECT {SWEEP} AS sweep, filename,
           json_extract_string(j, '$.lineage.git_commit')   AS git_commit,
           json_extract_string(j, '$.lineage.git_dirty')    AS git_dirty,
           json_extract_string(j, '$.lineage.data_sha256')  AS data_sha256,
           json_extract_string(j, '$.lineage.agent_model')  AS model,
           coalesce(j -> '$.switches', j)                   AS switches
    FROM (SELECT filename, content::JSON AS j FROM read_text('{R}/v2_*.config.json'))""")

if len(sys.argv) > 1:
    print(con.sql(sys.argv[1]))
    sys.exit()

print("pass@1 per sweep and mode")
print(con.sql("""SELECT sweep, mode, round(avg(completed::INT), 3) AS pass_at_1,
                        count(DISTINCT id) AS questions, count(*) AS runs
                 FROM runs GROUP BY sweep, mode ORDER BY min(filename), mode"""))
print("judge per sweep (out-of-domain excluded)")
print(con.sql("""SELECT sweep, mode, round(avg(faithfulness), 2) AS faith, round(avg(answer_relevancy), 2) AS ans_rel,
                        round(avg(contextual_relevancy), 2) AS ctx_rel, count(*) AS turns
                 FROM judge WHERE shape <> 'out_of_domain' GROUP BY sweep, mode ORDER BY min(filename), mode"""))
print("input tokens per run (sweeps that recorded them)")
print(con.sql("""SELECT sweep, shape, round(avg(input_tokens)) AS avg_input_tokens, count(*) AS runs
                 FROM runs WHERE input_tokens IS NOT NULL GROUP BY sweep, shape ORDER BY min(filename), shape"""))
print("sweep lineage")
print(con.sql("SELECT sweep, git_commit, git_dirty, data_sha256, model FROM sweeps ORDER BY filename"))
