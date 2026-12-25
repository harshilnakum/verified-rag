# Verifier dataset statistics

| Split | Examples | Groups | Documents | Tokens per example |
| --- | --- | --- | --- | --- |
| train | 3999 | 944 | 98 | about 668 |
| val | 498 | 114 | 59 | about 652 |
| test | 498 | 110 | 61 | about 686 |

Tokens are estimated as 1.4 per word.

## train

Labels: CONTRADICTED 1333, SUPPORTED 1333, UNSUPPORTED 1333

Sources: synthetic 3999

How the label was made: added detail 1013, entity 1003, negation 178, number or month 152, states it 1333, unrelated sentence 320

Claim words: mean 20.4, median 19, p95 38, max 66

Passage words: mean 456.5, median 452, p95 718, max 903

Largest documents: workloads-controllers-job 244, services-networking-service 169, workloads-controllers-deployment 155, configuration-manage-resources-containers 154, workloads-pods-pod-lifecycle 139, configuration-secret 120, storage-persistent-volumes 113, scheduling-eviction-evictionrequest-api 104

## val

Labels: CONTRADICTED 166, SUPPORTED 166, UNSUPPORTED 166

Sources: synthetic 498

How the label was made: added detail 128, entity 126, negation 28, number or month 12, states it 166, unrelated sentence 38

Claim words: mean 20.1, median 18, p95 37, max 73

Passage words: mean 445.9, median 434, p95 670, max 752

Largest documents: workloads-pods-pod-lifecycle 26, workloads-controllers-deployment 25, services-networking-service 24, workloads-controllers-job 21, workloads-workload-api-workloadbuilder 20, workloads-autoscaling-vertical-pod-autoscale 18, storage-persistent-volumes 17, scheduling-eviction-podgroup-scheduling 16

## test

Labels: CONTRADICTED 166, SUPPORTED 166, UNSUPPORTED 166

Sources: synthetic 498

How the label was made: added detail 128, entity 131, negation 20, number or month 15, states it 166, unrelated sentence 38

Claim words: mean 19.8, median 19, p95 36, max 57

Passage words: mean 470.4, median 444, p95 734, max 746

Largest documents: configuration-secret 36, workloads-controllers-deployment 32, storage-persistent-volumes 27, workloads-controllers-job 25, services-networking-network-policies 22, workloads-autoscaling-horizontal-pod-autoscale 21, workloads-controllers-statefulset 20, configuration-configmap 17

## Checks

- groups in two splits: 0
- claims in two splits: 21
