#!/bin/bash
cd "/Users/haileyduan/Documents/Project Folder" || exit 1

QUEUE_LOG="queue_log.txt"
echo "[$(date)] batch4 already finished. batch5 (pid 3155) and batch6 (pid 11044) running concurrently. Waiting for both..." >> "$QUEUE_LOG"

while kill -0 3155 2>/dev/null || kill -0 11044 2>/dev/null; do
  sleep 60
done

echo "[$(date)] batch5 and batch6 finished. Starting batch7 (with the make_outcome index-clip fix)..." >> "$QUEUE_LOG"

DEVIANCE_BATCH=batch7 DEVIANCE_WORKERS=3 python3 deviance_analysis.py >> deviance_analysis_batch7_log1.txt 2>&1

echo "[$(date)] batch7 finished. Starting batch8 (with the fix)..." >> "$QUEUE_LOG"

DEVIANCE_BATCH=batch8 DEVIANCE_WORKERS=3 python3 deviance_analysis.py >> deviance_analysis_batch8_log1.txt 2>&1

echo "[$(date)] batch8 finished. Re-running batch4 to retry its previously-skipped subjects with the fix..." >> "$QUEUE_LOG"

DEVIANCE_BATCH=batch4 DEVIANCE_WORKERS=3 python3 deviance_analysis.py >> deviance_analysis_batch4_log4_retry.txt 2>&1

echo "[$(date)] batch4 retry finished. Re-running batch5 to retry its previously-skipped subjects..." >> "$QUEUE_LOG"

DEVIANCE_BATCH=batch5 DEVIANCE_WORKERS=3 python3 deviance_analysis.py >> deviance_analysis_batch5_log3_retry.txt 2>&1

echo "[$(date)] batch5 retry finished. Re-running batch6 to retry its previously-skipped subjects..." >> "$QUEUE_LOG"

DEVIANCE_BATCH=batch6 DEVIANCE_WORKERS=3 python3 deviance_analysis.py >> deviance_analysis_batch6_log2_retry.txt 2>&1

echo "[$(date)] batch6 retry finished. Combining batch1-8 results..." >> "$QUEUE_LOG"

DEVIANCE_COMBINE="batch1,batch2,batch3,batch4,batch5,batch6,batch7,batch8" python3 deviance_analysis.py >> deviance_combine_log.txt 2>&1

echo "[$(date)] Combine finished. Queue script done." >> "$QUEUE_LOG"
