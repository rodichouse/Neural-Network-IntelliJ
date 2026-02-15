import org.apache.commons.math3.linear.Array2DRowRealMatrix;
import org.apache.commons.math3.linear.ArrayRealVector;
// (Heavily inspired by 3Blue1BrownVideo)

public class Tester {
    public static void main(String[] args) {
        Network net = new Network("Rand", 2,  2, 2);
        TrainNetwork.fillWithRand(net);
    }
}
