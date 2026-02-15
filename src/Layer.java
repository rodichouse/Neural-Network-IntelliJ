// Elliot R
// 8_2_2026
 // Layers for the Network, basically is a group of neurons with associated weight

import org.apache.commons.math3.linear.Array2DRowRealMatrix;
import org.apache.commons.math3.linear.ArrayRealVector;
import org.apache.commons.math3.linear.RealMatrix;
import org.apache.commons.math3.linear.RealVector;
import java.util.Arrays;

public class Layer {

    int lastLayerLength = 1; // If not initialized an int greater than 0 the matrices break
    int length;
    Neuron[] layerArray;
    RealMatrix W; // weights
    RealVector B; // biases

    public Layer(int length) {
        this.length = length;
        Neuron[] layerArray = new Neuron[length];
        for (int i = 0; i < this.length; i++) {
            layerArray[i] = new Neuron();
            layerArray[i].val = 0;
        }
        this.layerArray = layerArray;
        this.W = new Array2DRowRealMatrix(length, lastLayerLength);
        for (int i = 0; i < this.W.getRowDimension(); i++) {
            for (int j = 0; j < this.W.getColumnDimension(); j++) {
                this.W.setEntry(i, j, 0);
            }
        }
        this.B = new ArrayRealVector(length);
        for (int i = 0; i < this.B.getDimension(); i++){
            this.B.setEntry(i, 0);
        }
    }

    public Layer(Layer layer) {
        this.layerArray = new Neuron[layer.length];
        for (int i = 0; i < this.layerArray.length; i++) {
            this.layerArray[i] = new Neuron(layer.layerArray[i].val);
        }
        this.length = layer.length;
        this.lastLayerLength = layer.lastLayerLength;
        this.W = new Array2DRowRealMatrix(length, lastLayerLength);
        this.B = new ArrayRealVector(length);
        TrainNetwork.zeroMatrix(this.W);
        TrainNetwork.zeroVector(this.B);
    }

    public void updateNeuronValues(Layer lastLayer) {
        if (lastLayer.length == this.W.getColumnDimension()) {
            for (int i = 0; i < this.length; i++) {
                this.layerArray[i].val = ((this.W).operate(lastLayer.neuronVector()).add(this.B)).getEntry(i);
            }
        }
        else {
            System.exit(0);
        }
    }

    public void updateNeuronValues(RealVector input) {
        for (int i = 0; i < this.length; i++) {
            this.layerArray[i].val = ((this.W).operate(input).add(this.B)).getEntry(i);
        }
    }

    public RealVector neuronVector() {
        double[] values = new double[this.length];
        for (int i = 0; i < this.length; i++) {
            values[i] = this.layerArray[i].getCompressedVal();
        }
        return new ArrayRealVector(values);
    }

    public void printLayerNeurons(){
        for (Neuron neuron : this.layerArray) {
            System.out.println(neuron.val + ",");
        }
    }

    public void printLayerWeights(){
        System.out.println(this.W.toString());
    }

    public void printLayerBiases(){
        System.out.println(this.B.toString());
    }

}
