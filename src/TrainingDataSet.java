import java.util.ArrayList;
import java.util.Arrays;

public class TrainingDataSet {

    String name;
    ArrayList<TrainingExample> TrainingExampleSet;

    public TrainingDataSet(String name, TrainingExample...examples) {
        this.name = name;
        ArrayList<TrainingExample> TrainingExampleSet = new ArrayList<>();
        for (TrainingExample example : examples){
            TrainingExampleSet.add(example);
        }
        this.TrainingExampleSet = TrainingExampleSet;
    }
    public double cost(Network network){ // Mean Squared Error
        double accumulator = 0;
        for (TrainingExample trainingExample : this.TrainingExampleSet) {
            accumulator += trainingExample.cost(network);
        }
        return accumulator / this.TrainingExampleSet.size();
    }

}
