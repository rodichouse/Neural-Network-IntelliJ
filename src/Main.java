// (Heavily inspired by 3Blue1BrownVideo)

import org.apache.commons.math3.linear.ArrayRealVector;
import org.apache.commons.math3.linear.RealVector;

public class Main {
    public static void main (String[] args){
        Network net = new Network("XOR", 2, 2, 2, 1);
        TrainNetwork.fillWithRand(net);
        double[] input1 = {0, 0};
        double[] input2 = {0, 1};
        double[] input3 = {1, 0};
        double[] input4 = {1, 1};
        double[] output1 = {0};
        double[] output2 = {1};
        double[] output3 = {1};
        double[] output4 = {0};
        TrainingExample t1 = new TrainingExample(new ArrayRealVector(input1), new ArrayRealVector(output1));
        TrainingExample t2 = new TrainingExample(new ArrayRealVector(input2), new ArrayRealVector(output2));
        TrainingExample t3 = new TrainingExample(new ArrayRealVector(input3), new ArrayRealVector(output3));
        TrainingExample t4 = new TrainingExample(new ArrayRealVector(input4), new ArrayRealVector(output4));
        TrainingDataSet XORDataSet = new TrainingDataSet("XORDataSet", t1, t2, t3, t4);

        for (int i = 0; i < 100_000; i++) {
            Network grad = TrainNetwork.grad(net, XORDataSet);
            TrainNetwork.minusGrad(net, grad, 1);
        }
        System.out.println(toProbability(net.getOutputLayer(t1.input)));
        System.out.println(toProbability(net.getOutputLayer(t2.input)));
        System.out.println(toProbability(net.getOutputLayer(t3.input)));
        System.out.println(toProbability(net.getOutputLayer(t4.input)));
        System.out.println(XORDataSet.cost(net));

    }

    public static RealVector toProbability(RealVector vector) {
        RealVector r = new ArrayRealVector(vector.getDimension());
        for (int i = 0; i < vector.getDimension(); i++) {
            r.setEntry(i, Math.round(vector.getEntry(i)));
        }
        return r;
    }


}