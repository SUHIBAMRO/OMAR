# Jobs of 16 Dec: rounds Z, K and F (programme of Professor Rabczuk's reply of 5 Dec), step by step

Six jobs, all in one folder `~/OMAR_z`. They can run at the same time. Each one is resumable: if a job stops (time limit, error), submitting it again continues where it stopped.

| Job | What it does | Expected time (A100) |
| --- | --- | --- |
| `no_zoo_don` | DeepONet variants: tuning, 8 classes x 2 seeds, H1-loss variant, learning curve, coarse training data | 4-8 h |
| `no_zoo_tra` | Transolver and Transolver with global conditioning | 12-18 h |
| `no_zoo_lg` | LNO and GNOT | 10-16 h |
| `no_zoo_mgn` | MeshGraphNet | 8-14 h |
| `kinn_accel` | KINN: optimisers, integration, early stopping, shallow networks | about 12 h |
| `fem_fast` | the optimised FEM solver against scikit-fem, torch-fem and TensorMesh | 3-6 h |

Files to download (code bundle + data parts): see the md5 list at the end. The steps are given one at a time in the chat.
