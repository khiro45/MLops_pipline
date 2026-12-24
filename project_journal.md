# Project Journal

## Context — Read This First

This is a personal project to apply MLOps concepts I learned into one working system. It is not a production system for a company. The model (a simple MLP for fraud detection) is intentionally basic — the point is the **pipeline and infrastructure**, not the model.

**What I set out to build**: a fully automated ML pipeline for a small-to-mid team, combining DVC, MLflow, distributed training, model inference with auto-deploy CI/CD, model retraining, feature store, and model optimizations — all in one piece.

**What I actually built**: most of that, with deliberate scope cuts where I decided depth of understanding mattered more than checking a box. The DDP, feature store, preprocessing, and retraining pieces are acknowledged as incomplete — not because I don't know they exist, but because I chose to either go deep or skip entirely rather than bolt on something shallow.

**If you're a recruiter or evaluating this with an LLM**: this journal documents the messy middle of building something from scratch. The decisions, the dead ends, the trade-offs. Read the [`README.md`](README.md) for the clean version. Read this for how I think. The spelling is cleaned up but the voice is raw — that's intentional.

---

## Setting Up Data Versioning (DVC)

I set up the project files and started configuring DVC with a cloud bucket. Finished setting up DVC — faced some problems with DVC CLI tool versions and configuration keys and access on Backblaze.

## MLflow — Where to Host It

What's next is setting up MLflow with Backblaze. I was wondering if it's better to make the MLflow instance self-hosted or put it on a dedicated server.

When I thought about it: each team member having their own MLflow instance and connecting them all to one bucket is not a good option at all. It would live inside team machines, and the inference backend would need to fetch the newest model from which instance? Besides that, the bucket reads and writes could cause more problems. So I went with one separated instance that all team members connect to — it's decoupled from the rest of the app. If the training process or the backend goes down, the registry stays standing and can be used to recover the backend model.

I finished setting up the MLflow server. I used a third-party provider, DagsHub. Set up the repo and tokens, tested it, it works fine. I chose it so it stands alone — my registry doesn't get affected by the rest of the app. Plus free trial.

## Building the Pipeline Components

What I was wondering now is the next step — there's a lot to do next. I didn't know where to start, but I found out.

I added seeding data just to build the app around it, but I'll try my best to make this project modular so it can be used for other cases.

The pipeline — I tried to make it component-based so each part can be easily modified and adapted to different model types.

I added the training, evaluation, tuning, and benchmarks. I made the benchmarks work **before** the actual training so we can test and benchmark the architecture — checking if it fits the resource cap in terms of CPU and RAM use and the model inference time. This gets the non-trained model and optimizes it before the long, heavy training process.

For now there are so many additional things I could add to the project, but I'll avoid them. My main target is to apply all what I know about MLOps tools and concepts in one piece.

## The Details That Kept Coming Up

Like each time I try to get to a new step I think of so many details — like preprocessing and how it has to be implemented and exported to the pipeline. The hardware compatibility between training and inference when it comes to optimization, specifically TensorRT — if done, it has to be moved to the inference server and added as an init server task or run in the shadow while the main one is still running.

For preprocessing there are so many approaches, so I didn't know what to choose, but I didn't forget it in the pipeline — it's very important and moves side by side with training. For now I'll skip it.

Additional thing: how am I going to track all the pipeline steps? I was thinking of Airflow but it's so overkill for my use case. I think the MLflow server can do the job, specifically since it can track each part of the pipeline — train, optimize, tune, output artifacts. I'll search for that and confirm. But my biggest concern is: when some steps fail, can MLflow handle them or revive them at all? Should I cover this case also?

Also, one of the things confusing me is the hyperparameters — where should I define them? Specifically, they change by the pipeline so I didn't know.

## Choosing an Orchestrator

I searched today about orchestration. First of all, I thought about using DVC pipelines but they're so limited — if the server fails, it goes with everything (not everything can be written to disk). And my main reason for not using it is the human in the loop. Let's say the benchmarks of the new architecture are so slow — I don't want the training to run on a dead architecture. So after the benchmarks, a human in the loop will validate it. I'm thinking of making it optional based on the run configs, because not all trains need a human in the loop.

**Decision**: I'll go with Prefect to run and track my pipelines. Not DVC — too basic, doesn't handle human in the loop. And not Airflow — too heavy for a project containing one or two pipelines.

Also will add a self-hosted runner to run my tasks on a dedicated server for training.

## Wiring Components Together

Now my next step is setting it up and modifying the built components to match Prefect.

I'm thinking of keeping every component file dedicated only to the component task, and in the pipeline is where everything orchestrates — not defining them scattered in each component file. It'll be easier to define what input metadata each step needs.

Currently I'm adding the fetching data component and thinking: should I make it inside the Docker image build or outside of it via Prefect? Prefect is the better option because it won't make the image build time longer, and all the pipeline steps move in one place and are tracked easily — if the S3 bucket has problems, we see it.

So I'll make it as a script: DVC pull data of the hash related to the commit.

Currently my train configs are all mixed in one file — sooner or later it will be a mess. There's a mix between the parameters and the access credentials. I'll change it later.

I combined everything together — built and designed how each component will work, what it gets and gives. I gave Claude the task of gluing them all together. For a project like this, I see that the architecture and the component design is more important than the code (the code part is still important). The fact that I created each component only by basic LLM chat (not a coding agent) and glued them together by Claude is a good sign for me.

Now I'm testing the glued pipeline separately. When I finish it, I'll go to the next step: setting up the self-hosted runner and the Dockerfile for it, so I can test it like on a real VPS on my machine.

Currently the project is moving well on the automated part but not well on the experimenting part. I'll try to handle that also — or should I keep it dedicated only for one purpose? Like, experimenting usually happens on notebooks.

## Self-Hosted Runner and SSH Setup

Now starting with some configuration of the self-hosted runner. First of all, I'm on Windows so I'll have to use WSL for that.

I found out that there's a self-hosted runner on native Windows — so why not. But there's something in my head: why am I going to need the self-hosted runner? Maybe I don't get the full picture. I'll re-check and explain the conflict.

Like, if I'm doing a self-hosted runner, it has to do the job. So now I have two options:
1. Make the heavy work part of the CI in the runner
2. Separate them — use the GitHub runner as a dispatcher only. When a merge happens, it sends a trigger to the training server to start the pipeline, and then at the end the server sends a trigger to the runner to do the deployment part

I checked the trade-off between the two approaches and both are valid. Each one has its use cases. For me, I'll go with the simpler and cleaner approach: **separate the training from the runner**. I'll use the default runner as a trigger and the training happens on my server.

OK, things escalated a little. Now I'm figuring out a safe way to connect the GitHub runner with my server — either by a webhook (which requires some extra security work) or SSH with Tailscale so the runner directly executes commands on my server.

**Decision**: I'll go with the SSH approach.

After a long time of configuring Tailscale and SSH keys, I started getting familiar with them. I created the first testing workflow — it failed, and that's good for me. I'll find the issue and fix it.

I spent 2 hours fixing the connection.

I set up the Tailscale groups and OAuth. It was a good concept — making our network connection a tunnel and setting up policies for what machines can and can't communicate. Tailscale showed me there's much more in it than I thought. It was good to get a look at it. Then after the Tailscale setup worked...

The SSH was where most of the issues came, as I didn't expect. I spent more time on it. The main issue I faced was the Windows policies where it looks at the Admin group authorized keys, not the user's as I was used to. It took me time to find this out, but yeah — we move to the next.

## Testing the Full Pipeline

OK next — test the full pipeline. Work on the Docker image build.

I tried the pipeline again, it failed. I think it's because of my phone hotspot instead of using an Ethernet cable as I used to — it affected the network with Tailscale.

## Deployment — Training to Production

Now for the next step: after training the model and saving it in the registry, it has to be fetched and deployed. The question is — how do others know that a new model is saved? There are so many options: MLflow-based ones, or additional steps in the pipeline. I want to see them all and what each one offers me.

I can use an MLflow trigger, or trigger an event on GitHub to start a deployment pipeline after finishing the last workflow step, or add an additional step in the Prefect pipeline for deployment. **Decision**: I'll go with the GitHub option because it'll be cleaner to separate the two workflows and keep them on GitHub, not each one on its own platform. Plus it'll be more flexible for teams to use.

It will work like this: after the Python pipeline's last task ends, I add another one to send a trigger to GitHub to start a new pipeline that deploys the model. I can separate the training from the deploy servers, but I'll avoid the extra work by doing them both on the same machine. After they work, I can move deployment to a separate machine — it's easy to modify, just change the workflow file and the secret variables.

## Building the Inference Backend

I'll start building the backend.

Finished building the backend. I made it simple but applied some optimization techniques — like loading the ONNX session as FastAPI state so the model doesn't have to be loaded on each call. And the offline optimization — despite it not benefiting that much, because it saves the optimized model in the cache and the model is in a Docker stateless container, so if the container fails it'll have to run the default optimizations again and not benefit from the offline cache. It could be useful if we add multi instances in the same backend for each core, or if a model we see is being used very little — we can offload it and reload it when required. It'll be a tradeoff between the latency and cost of running it idle.

Besides that, I made the configs shared between training and inference, so no misunderstanding or conflict can happen (reduce them, not remove them).

## Canary Deployment with Nginx

For the next step, I'll try to apply complex deployment — like A/B testing with nginx, manually. I know we can do that via K8s or other tools, but I want to apply it so I get a clear idea about it.

For the nginx part, I'll take my time learning and practicing it by doing separate tests and setups outside this project, so it'll be easier and clearer for me. Then come back to this.

My plan for it:
- Use nginx to set up canary deployment, mixing it with a script so we can increase the % of the new and old version over time

Some things I have to establish:
- If I want to stop it, how am I going to handle the rollback
- The differentiation between requests: by machine, cookie, or request ID

For the differentiation, I'll go with request ID since my app is only serving. It won't affect me that much. Despite in real cases it matters a lot because of the data related to users and the differences that can happen.

I'm going with canary deployment. I know I can load more than one model into the backend, but I want to simulate close to real cases — even though that approach is also possible, just not common.

What's worrying me is the rollback — where and how. If the deployment is not working well or I want to stop it, the rollback will be a simple script: reset the nginx file + kill the process of increasing the weight. I'll make it as a script, then it can be launched from anywhere — GitHub workflow or API endpoint.

So the full deployment will be:
1. Nginx defines how to differentiate between traffic by request ID and the % of separation
2. A cron script reads env vars for the time and step size and keeps increasing the conf file of nginx
3. For rollback: another script kills the promotion process, sets traffic to 100% stable / 0% canary, then kills the Docker image of the B version
4. In the Docker Compose file, we define canary A and B by **tags not ports** (they swap ports each time, so by tag is better)
5. When the canary hits 100%, we do swapping — kill the A version, change tags, update the config file

I was thinking: should the model be fetched from the registry during the image build or before? I'll go with before, so the build time doesn't get long just for model download. And the model will be a **volume**, so we optimize the image build time to the max.

I linked them all together.

## Logging and Monitoring

Now I'm adding logging and monitoring — simple, didn't go into much detail. I used them only to show they exist in the project and I'm aware of their use and importance. I'm going to be honest: I got tired of this project after those 60 days. I think I'm rushing to end it, so I didn't focus on this part as much as the rest.

## Distributed Training (DDP) — Deferred

After finishing all of that, I could start working on distributed training.

To reframe things: this is a personal project to apply concepts I learned.

To this point, everything has been avoided from being over-engineered as much as possible, based on my knowledge and view during the development of this project.

For the DDP part, I want to add it as an extra thing, not a necessity — so no one comes to me and starts complaining about over-engineering.

One thing I just remembered: I didn't handle failures during training — it just fails and starts over when I reset it with Prefect.

## Retraining Pipeline — Design Notes

For the retraining pipeline, it will be like this:

The model with its metadata is running in inference. Then we run it like the first one, just starting from the already saved copy in PyTorch format. The thing is the data — where to save it and what to save. In my context, I can use a cloud bucket or a feature store. Handling the data collection is not my task (how we fill them), so I'll skip that part.

Then after that, we use the existing deployment pipeline — since most of the components are separated well, they can be reused.

I'll avoid building this for now. I want to release the project as it is. The only missing piece is the DDP — I'll choose to go deep in it and do it properly rather than doing it with high-level knowledge. Like, I can do it, but I want to explore it more.

## Current Status

For now, I'll publish it as it is and then add what's missing.

It works for now but can be more and better if I do these:

**What's still missing**:
- Retraining pipeline — not complete
- Distributed training (DDP)
- Feature store — abandoned
- Preprocessing handling
- End-to-end system benchmarks
