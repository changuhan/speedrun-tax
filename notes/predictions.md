## Template

```
## YYYY-MM-DD - box name
- Q:
- Prediction:
- Result:
- Lesson:
```

## 2026-12-14 - CIFAR-10-C check

- Q: Are `labels[:10000]` the same as the CIFAR-10 test labels? If yes, what does that mean?
- Prediction: Yes CIFAR-10-C and CIFAR-10 are basically same label with just different permuted data
- Result: fog: (50000, 32, 32, 3) uint8 | labels: (50000,) uint8 | y_test: int64, labels[:10000] == y_test: True, block 1 == block 2: True
- Lesson:
