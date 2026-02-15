import org.apache.commons.math3.linear.RealVector;

public class TrainingExample {

    RealVector input;
    RealVector desiredOutput;

    public TrainingExample(RealVector input, RealVector desiredOutput){
        this.input = input;
        this.desiredOutput = desiredOutput;
    }

    public double cost(Network network){ // Mean Squared Error
        double sum = 0;
        for (int i = 0; i < this.desiredOutput.getDimension(); i++) {
            sum+= Math.pow(this.desiredOutput.getEntry(i) - network.getOutputLayer(this.input).getEntry(i), 2);
        }
        return sum / this.desiredOutput.getDimension();
    }
}
