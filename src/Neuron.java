// Elliot R
 // 8_2_2026
 // Neurons for the Neural Network

public class Neuron {
    static int numNeurons = 0;

    double val;

    Neuron(){
        numNeurons++;
    }

    Neuron(double val){
        numNeurons++;
        this.val = val;
    }

    public double getCompressedVal() {
        return TrainNetwork.sig(this.val);
    }
}
