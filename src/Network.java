import org.apache.commons.math3.linear.Array2DRowRealMatrix;
import org.apache.commons.math3.linear.ArrayRealVector;
import org.apache.commons.math3.linear.RealVector;

public class Network {

    String name;
    int numLayers;
    int inputLayerLength;
    Layer[] network;

    Network(String name, int numLayers, int inputLayerLength) {
        this.name = name;
        this.numLayers = numLayers;
        this.network = new Layer[numLayers];
        this.inputLayerLength = inputLayerLength;
    }

    Network(String name, Layer[] network, int inputLayerLength) {
        this.name = name;
        this.network = network;
        this.inputLayerLength = inputLayerLength;
    }

    Network(String name, int inputLayerLength, int...layersLength) {
        this.name = name;
        this.inputLayerLength = inputLayerLength;
        this.numLayers = layersLength.length;
        this.network = new Layer[numLayers];
        network[0] = new Layer(layersLength[0]);
        network[0].W = new Array2DRowRealMatrix(layersLength[0], inputLayerLength);
        network[0].B = new ArrayRealVector(layersLength[0]);
        for (int i = 1; i < numLayers; i++) {
            network[i] = new Layer(layersLength[i]);
            network[i].W = new Array2DRowRealMatrix(layersLength[i], layersLength[i - 1]);
            network[i].B = new ArrayRealVector(layersLength[i]);
        }
    }

    Network(Network net){ // Constructor that makes a copy
        this.name = "copy";
        this.numLayers = net.numLayers;
        this.inputLayerLength = net.inputLayerLength;
        this.network = new Layer[net.numLayers];
        this.network[0] = new Layer(net.network[0]);
        this.network[0].W = new Array2DRowRealMatrix(net.network[0].length, inputLayerLength);
        this.network[0].B = new ArrayRealVector(net.network[0].length);
        TrainNetwork.zeroMatrix(this.network[0].W);
        TrainNetwork.zeroVector(this.network[0].B);
        for(int i = 1; i < this.network.length; i++){
            this.network[i] = new Layer(net.network[i]);
            this.network[i].W = new Array2DRowRealMatrix(net.network[i].length, net.network[i - 1].length);
            TrainNetwork.zeroMatrix(this.network[i].W);
            this.network[i].B = new ArrayRealVector(net.network[i].length);
            TrainNetwork.zeroVector(this.network[i].B);
        }
    }

    public RealVector getOutputLayer(RealVector input) {
        if (this.inputLayerLength == input.getDimension()) {
            this.network[0].updateNeuronValues(input);
            for (int i = 1; i < network.length; i++) {
                this.network[i].updateNeuronValues(network[i - 1]);
            }
            return network[network.length - 1].neuronVector();
        }
        else  {
            System.out.println("input length mismatch in " + this.name);
            System.exit(0);
            return null;
        }
    }
}
