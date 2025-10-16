Speaker independend emotion gathering from voice recordings.

I chose two speakers (male and female), for validation dataset, two other (also male and female) for the test dataset, and the rest was left for training. i was trying to choose ones with unremarkable voice characteristics (there were some with wierd voices, i decided to leave those in the train dataset so the model is better adapted)

Luckily, the class counts were pretty normal - no 0 amounts of any emotion in val or test set, or high counts

immediatly i noticed that the same model that was enough to gain a pretty solid accuracy in the shuffled speaker database, 
was absolutely terrible. It kept predicting only one class. 

Shuffling the train dataset fixed this one class prediction error, but the accuracy was still pretty poor - capping at about 0.23


Then i decided to make the model bigger - two pararel convolution parts, each of two convolution layers, one was 1d, and the other 2d,
and changed the order of the last two dense layers.

this improved the accuracy just a little, overfitting was visible while maintaining about 0.3 f1 score on test set

i decided to add all the other features and increase the batchsize to 16 - because in the accuracy graph, there were quite significant jumps between each epoch visible, this didnt improve anything.

I changed the input shape of the model to be A 3d tensor of 3 channel dims instead of a matrix with one channel dim
    - this didnt help at all.

Next i tried to remove the .repeat() and reshuffle each epoch of the train ds, since before shuffling it was sampling only one small subset of the ds.   this changed the learning process of the model a bit - 
    - it started slower but each epoch was actually slowly getting better. it was a lot more stable, but also slower and still i wasnt able to go past a certain loss amount. 

next i can try to remove reducerlonplateau, because later in the training process, it goes to stupidly low values, and seems to be stuck within a local minimum.