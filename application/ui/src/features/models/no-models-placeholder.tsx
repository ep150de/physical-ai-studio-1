import { Button, Content, DialogTrigger, Flex, Heading, IllustratedMessage, Text, View } from '@geti-ui/ui';

import { ReactComponent as EmptyIllustration } from './../../assets/illustration.svg';
import { SchemaJob } from '../jobs/use-job-cache';
import { TrainModelDialog } from './train-model-dialog/train-model-dialog';
import { TrainRLPolicyDialog } from './train-rl-dialog/train-rl-dialog';

export const NoModelsPlaceholder = ({ onJobCreated }: { onJobCreated?: (job: SchemaJob) => void }) => {
    return (
        <Flex margin={'size-200'} direction={'column'} height='100%'>
            <IllustratedMessage>
                <EmptyIllustration />
                <Content> Currently there are no trained models available. </Content>
                <Text>
                    Record a dataset to train an imitation model, or launch an RL policy run directly for MicroDuck.
                </Text>
                <Heading>No trained models</Heading>
                <View margin={'size-100'}>
                    <Flex gap={'size-150'} justifyContent={'center'}>
                        <DialogTrigger>
                            <Button variant='secondary'>Train RL policy</Button>
                            {(close) => (
                                <TrainRLPolicyDialog
                                    close={(job) => {
                                        if (job) onJobCreated?.(job);
                                        close();
                                    }}
                                />
                            )}
                        </DialogTrigger>
                        <DialogTrigger>
                            <Button variant='accent'>Train model</Button>
                            {(close) => (
                                <TrainModelDialog
                                    close={(job) => {
                                        if (job) onJobCreated?.(job);
                                        close();
                                    }}
                                />
                            )}
                        </DialogTrigger>
                    </Flex>
                </View>
            </IllustratedMessage>
        </Flex>
    );
};
