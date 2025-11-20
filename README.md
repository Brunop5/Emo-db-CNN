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

removing reduceonpleateau didnt help.


1. made the model bigger because the training loss was plateauing on not good enough levels
    - this fixed the training loss - keeps going down

2. removed regularization to have a baseline
    - this showed me a solid overfit after about 50 epochs. improved the model:
    1. added more filters and neurons to dense layers
    (1,5). batch normalization and activation to conv layers
        - batch normalization and activation seem to have absolutely broken the model.
        losses separate super soon and val loss keeps getting worse.
        training loss reaches not so good level too
    - not much improvement

3. added 0.7 dropouts after many layers, to see what extreme regularisation does
    - a pretty smooth downwards graph, with small spikes up and down, val and train loss didnt separate visibly within 200 epochs

4. changing batch sizes
    - tried 8 from 4:
        - not a big difference, lightly bigger jumps, little worse ending loss

    - 2:
        - one huge loss jump made the graph look different, just a little worse final loss, and we can see small loss splitting at the end of val and train

    - 32:
        - not a big difference either

    going with batchsize 4, since it had the best result (very close one), and 1000 epochs

5. trying out with 1000 epochs
    - revealed that with such regularization, train loss again plateaus, and val loss stays fixed in one place after about 300 epochs
    - not usable

    (5.5) tried to lower the dropoout, but it performed much worse and overfitted sooner


 --- BEST SO FAR ---
6. tried to add data augmentation to make the generalisation better(random small noise)
    - improved the performance just a little, not a huge difference tho
    - final accuracy with this was about 0.5, loss 1.44

    6.1 made the model bigger
        - the loss is nan??
        - absolutely broke down

    6.2 next try to change the model based on paper photo. (make it bigger)

 -------------------
    
7. changed to simple vector features and tested a simple model on them
    - much slower learning, but also seems a lot more persistent, after 400 epochs no loss split yet.
    - making it bigger or removing dropout breaks it completely, gets stuck within local minima of 0.1 acc

    7.1 tried to add noise, and increase the starting learning rate
        vector features are not the way...



    