import org.apache.commons.math3.linear.RealMatrix;
import org.apache.commons.math3.linear.RealVector;

import java.util.Collections;

public class TrainNetwork {
    private TrainNetwork() {

    }

    public static Network grad(Network networkToBeTrained, TrainingExample trainingExample) {
        Network gradVals = new Network(networkToBeTrained);// I know this is
        // somewhat convoluted and possibly bad practice, but the neuron vals will store the
        // deltas, and W and B will store the grad vals
        // then there will be a new method to average all of them, and then one to apply it to
        // an existing network

        RealVector desiredOutput = trainingExample.desiredOutput;
        RealVector output = networkToBeTrained.getOutputLayer(trainingExample.input);

        for (int i = 0; i < gradVals.network[gradVals.numLayers - 1].length; i++){
            gradVals
                    .network[gradVals.numLayers - 1]
                    .layerArray[i].val =
                    2 / (double) (desiredOutput.getDimension()) * (output.getEntry(i) - desiredOutput.getEntry(i))
                    * output.getEntry(i)
                    * (1 - output.getEntry(i));


        }

        for (int L = gradVals.numLayers - 2; 0 <= L; L--){ // layer L
            for (int j = 0; j < gradVals.network[L].length; j++){ // jth item in layer L
                double sum = 0;
                double a = networkToBeTrained.network[L].layerArray[j].getCompressedVal();
                for (int k = 0; k < gradVals.network[L + 1].length; k++){ // kth items in layer L + 1
                    sum += gradVals.network[L + 1].layerArray[k].val // del_k ^ (L + 1)
                            * networkToBeTrained.network[L + 1].W.getEntry(k, j); // W_kj ^(L + 1)
                }
                gradVals.network[L].layerArray[j].val = sum * (a) * (1-a);
            }
        }

        for (int j = 0; j < gradVals.network[0].W.getRowDimension(); j++){ // weight values for first layer
            for (int k = 0; k < gradVals.network[0].W.getColumnDimension(); k++){
                double del = gradVals.network[0].layerArray[j].val;
                double a = trainingExample.input.getEntry(k);
                gradVals.network[0].W.setEntry(j, k, del * a);
            }

        }

        for (int L = 1; L < gradVals.numLayers; L++){ // weight values for the rest of the layers
            for (int j = 0; j < gradVals.network[L].W.getRowDimension(); j++){
                for (int k = 0; k < gradVals.network[L].W.getColumnDimension(); k++){
                    double del = gradVals.network[L].layerArray[j].val;
                    double a = networkToBeTrained.network[L - 1].layerArray[k].getCompressedVal();
                    gradVals.network[L].W.setEntry(j, k, del * a);
                }
            }
        }

        for (int L = 0; L < gradVals.numLayers; L++){
            for (int j = 0; j < gradVals.network[L].B.getDimension(); j++){
                double del =  gradVals.network[L].layerArray[j].val;
                gradVals.network[L].B.setEntry(j, del);
            }

        }
        return  gradVals;
    }

    public static Network grad(Network networkToBeTrained, TrainingDataSet data) {
        Collections.shuffle(data.TrainingExampleSet);
        Network net = new Network(networkToBeTrained);
        for (TrainingExample t : data.TrainingExampleSet){
            double numExamples = data.TrainingExampleSet.size();
            TrainNetwork.add(net, TrainNetwork.grad(networkToBeTrained, t), (1.0)/ numExamples);
        }
        return net;
    }

    public static void minusGrad(Network net, Network net2, double learningRate) {
        for (int L = 0; L < net.numLayers; L++){
            for (int j = 0; j < net.network[L].W.getRowDimension(); j++){
                for (int k = 0; k < net.network[L].W.getColumnDimension(); k++){
                    double original = net.network[L].W.getEntry(j, k);
                    double gradVal = net2.network[L].W.getEntry(j, k);
                    net.network[L].W.setEntry(j, k, original - learningRate * gradVal);
                }
            }
            for (int k = 0; k < net.network[L].B.getDimension(); k++){
                double original = net.network[L].B.getEntry(k);
                double gradVal = net2.network[L].B.getEntry(k);
                net.network[L].B.setEntry(k, original - learningRate * gradVal);
            }
        }
    }

    public static void add(Network net, Network net2, double learningRate) {
        for (int L = 0; L < net.numLayers; L++){
            for (int j = 0; j < net.network[L].W.getRowDimension(); j++){
                for (int k = 0; k < net.network[L].W.getColumnDimension(); k++){
                    double original = net.network[L].W.getEntry(j, k);
                    double gradVal = net2.network[L].W.getEntry(j, k);
                    net.network[L].W.setEntry(j, k, original + learningRate * gradVal);
                }
            }
            for (int k = 0; k < net.network[L].B.getDimension(); k++){
                double original = net.network[L].B.getEntry(k);
                double gradVal = net2.network[L].B.getEntry(k);
                net.network[L].B.setEntry(k, original + learningRate * gradVal);
            }
        }
    }



    public static double sig(double o) { // sigmoid / logistic function
        return 1.0 / (1.0 + Math.exp(-o));
    }

    public static void fillWithRand(Network network){
        for (Layer lay : network.network) {
            fillWithRand(lay.W);
            fillWithRand(lay.B);
        }
    }

    public static void fillWithRand(RealVector v){
        for (int i = 0; i < v.getDimension(); i++){
            v.setEntry(i, ((Math.random()*0.3) * 2 - 0.3));
        }
    }

    public static void fillWithRand(RealMatrix m){
        for (int i = 0; i < m.getRowDimension(); i++) {
            for (int j = 0; j < m.getColumnDimension(); j++) {
                m.setEntry(i, j, (2* (Math.random()*0.3) - 0.3));
            }
        }
    }

    public static void zeroMatrix(RealMatrix m){
        for (int i = 0; i < m.getRowDimension(); i++) {
            for (int j = 0; j < m.getColumnDimension(); j++) {
                m.setEntry(i, j, 0);
            }
        }
    }

    public static void zeroVector(RealVector v){
        for (int i = 0; i < v.getDimension(); i++) {
            v.setEntry(i, 0);
        }
    }
}
