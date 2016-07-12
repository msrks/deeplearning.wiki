* Launch Tensorboard

```
  $ tensorboard --logdir=<logdir> --port=<port>
``` 

* Fine Tuning(TFlearn)

  -> restore=False

```
  softmax = fully_connected(network, num_classes, restore=False)
```