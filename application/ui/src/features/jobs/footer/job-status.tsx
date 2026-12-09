import { useState } from 'react';

import { Flex, ProgressCircle, Text, View } from '@geti-ui/ui';
import useWebSocket from 'react-use-websocket';

import { fetchClient } from '../../../api/client';
import { SchemaRlTrainJob, SchemaTrainJob } from '../../../api/openapi-spec';

type ActiveTrainingJob = SchemaTrainJob | SchemaRlTrainJob;

const TrainingJobStatus = ({ job }: { job: ActiveTrainingJob }) => {
    if (job?.status !== 'pending' && job?.status !== 'running') {
        return null;
    }

    return (
        <View width='100%' height='100%'>
            <Flex gap='size-100' alignItems={'center'} height='100%'>
                <ProgressCircle value={job.progress} size='S' />
                <Text
                    UNSAFE_style={{
                        color: 'var(--spectrum-global-color-gray-700)',
                    }}
                >
                    Status:
                </Text>
                <Text
                    UNSAFE_style={{
                        color: 'var(--spectrum-global-color-gray-800)',
                    }}
                >
                    {job.message ? `${job.message} (${job.payload.model_name})` : `Training ${job.payload.model_name}`}
                </Text>
                <Text
                    UNSAFE_style={{
                        color: 'var(--spectrum-global-color-gray-700)',
                    }}
                >
                    {job.progress}%
                </Text>
            </Flex>
        </View>
    );
};

export const JobStatus = () => {
    const [job, setJob] = useState<null | ActiveTrainingJob>(null);

    const onMessage = ({ data }: WebSocketEventMap['message']) => {
        const message_data = JSON.parse(data);

        if (message_data.event === 'JOB_UPDATE') {
            setJob(message_data.data as ActiveTrainingJob);
        }
    };

    const {} = useWebSocket(fetchClient.PATH('/api/jobs/ws'), {
        shouldReconnect: () => true,
        onMessage: (event: WebSocketEventMap['message']) => onMessage(event),
    });

    if (job?.type === 'training' || job?.type === 'rl_training') {
        return <TrainingJobStatus job={job} />;
    }

    return null;
};
