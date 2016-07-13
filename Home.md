# Tips for Deep Learning 

## 1. Tensorflow/tflearn 

### Launching Tensorboard
```bash
  >$ tensorboard --logdir=<logdir> --port=<port>
``` 

### from numpy to tensor
```python
  1. tf.convert_to_tensor(np.array)
  2. tf.placeholder
```

### Fine Tuning(TFlearn)
restore=False
```python
  softmax = fully_connected(network, num_classes, restore=False)
```

