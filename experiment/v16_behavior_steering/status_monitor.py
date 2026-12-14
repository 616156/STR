"""Maintain local progress artifacts; no external notifications or model changes."""
from current_status import *
if __name__=='__main__':
    while not (OUT/'full_experiment_complete.json').exists():
        try:run()
        except Exception as exc:log({'status_monitor_error':str(exc)})
        for _ in range(5):
            if (OUT/'full_experiment_complete.json').exists():break
            time.sleep(60)
