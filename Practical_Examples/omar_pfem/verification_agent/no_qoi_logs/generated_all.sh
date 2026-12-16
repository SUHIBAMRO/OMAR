#!/bin/bash
# Round M data: pilot, 10 test samples and coarse-FEM QoIs of each generated class (local, CPU), after the
# mesh-variant generation has finished.
cd "$(dirname "$0")/../../.."
while pgrep -f meshvar_all.sh > /dev/null; do sleep 30; done
for c in $(python3 -c "import json;print(' '.join(s['name'] for s in json.load(open('omar_pfem/verification_agent/generated_classes.json'))))"); do
  PYTHONPATH=. python3 -m omar_pfem.verification_agent.class_generator generate $c >> omar_pfem/verification_agent/no_qoi_logs/generated_$c.log 2>&1
done
