#!/usr/bin/env bash
# Creates everything the backend needs on AWS, with the AWS CLI. Safe to rerun:
# each step skips what already exists.
#
#   BUDGET_EMAIL=you@example.com bash infra/aws_setup.sh
#
# Needs: AWS CLI v2 logged in (aws login), Docker, and YOUTUBE_API_KEY in .env.
# Creates, in us-east-1:
#   - a monthly cost budget that emails BUDGET_EMAIL at 50% and 100%
#   - an ECR repository for the image, keeping the last 5 images
#   - the YouTube API key as an encrypted SSM parameter
#   - a CloudWatch log group, 14 days of logs
#   - IAM roles: task execution, ECS infrastructure, and GitHub Actions deploy (OIDC)
#   - an ECS cluster and an ECS Express Mode service: Fargate tasks behind a
#     load balancer with an HTTPS URL
set -euo pipefail

REGION=us-east-1
APP=ai-slop-detector
GITHUB_REPO=HarshveerThind/ai-slop-detector
BUDGET_USD=${BUDGET_USD:-80}
CPU=1024          # 1 vCPU
MEMORY=3072       # 3 GB, a scan with audio peaks at about 1.1 GB
PORT=8000
PARAM=/$APP/youtube-api-key
LOG_GROUP=/ecs/$APP

export AWS_REGION=$REGION AWS_DEFAULT_REGION=$REGION AWS_PAGER=""
cd "$(dirname "$0")/.."

: "${BUDGET_EMAIL:?Set BUDGET_EMAIL to the address that should get cost alerts}"
ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
ECR_URI=$ACCOUNT.dkr.ecr.$REGION.amazonaws.com/$APP
echo "Account $ACCOUNT, region $REGION"

exists() { "$@" > /dev/null 2>&1; }

# ---------- budget ----------
if exists aws budgets describe-budget --account-id "$ACCOUNT" --budget-name "$APP-monthly"; then
  echo "budget: exists"
else
  aws budgets create-budget --account-id "$ACCOUNT" \
    --budget "{\"BudgetName\":\"$APP-monthly\",\"BudgetLimit\":{\"Amount\":\"$BUDGET_USD\",\"Unit\":\"USD\"},\"TimeUnit\":\"MONTHLY\",\"BudgetType\":\"COST\"}" \
    --notifications-with-subscribers "[
      {\"Notification\":{\"NotificationType\":\"ACTUAL\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":50,\"ThresholdType\":\"PERCENTAGE\"},
       \"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"$BUDGET_EMAIL\"}]},
      {\"Notification\":{\"NotificationType\":\"FORECASTED\",\"ComparisonOperator\":\"GREATER_THAN\",\"Threshold\":100,\"ThresholdType\":\"PERCENTAGE\"},
       \"Subscribers\":[{\"SubscriptionType\":\"EMAIL\",\"Address\":\"$BUDGET_EMAIL\"}]}]"
  echo "budget: created, \$$BUDGET_USD a month"
fi

# ---------- ECR ----------
if exists aws ecr describe-repositories --repository-names "$APP"; then
  echo "ecr: exists"
else
  aws ecr create-repository --repository-name "$APP" \
    --image-scanning-configuration scanOnPush=true > /dev/null
  aws ecr put-lifecycle-policy --repository-name "$APP" --lifecycle-policy-text \
    '{"rules":[{"rulePriority":1,"description":"keep the last 5 images","selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":5},"action":{"type":"expire"}}]}' > /dev/null
  echo "ecr: created"
fi

# ---------- the API key, never printed ----------
KEY=$(grep -E '^YOUTUBE_API_KEY=' .env | head -1 | cut -d= -f2- | tr -d '\r" ')
[ -n "$KEY" ] || { echo "YOUTUBE_API_KEY is missing from .env"; exit 1; }
aws ssm put-parameter --name "$PARAM" --type SecureString --value "$KEY" --overwrite > /dev/null
unset KEY
PARAM_ARN=arn:aws:ssm:$REGION:$ACCOUNT:parameter$PARAM
echo "ssm: $PARAM stored"

# ---------- logs ----------
if [ -z "$(aws logs describe-log-groups --log-group-name-prefix "$LOG_GROUP" --query "logGroups[?logGroupName=='$LOG_GROUP'].logGroupName" --output text)" ]; then
  aws logs create-log-group --log-group-name "$LOG_GROUP"
fi
aws logs put-retention-policy --log-group-name "$LOG_GROUP" --retention-in-days 14
echo "logs: $LOG_GROUP"

# ---------- IAM ----------
role() {  # role NAME TRUST_JSON
  if exists aws iam get-role --role-name "$1"; then
    aws iam update-assume-role-policy --role-name "$1" --policy-document "$2"
  else
    aws iam create-role --role-name "$1" --assume-role-policy-document "$2" > /dev/null
  fi
  echo "iam: role $1"
}

EXEC_ROLE=$APP-task-execution
role "$EXEC_ROLE" '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ecs-tasks.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam attach-role-policy --role-name "$EXEC_ROLE" \
  --policy-arn arn:aws:iam::aws:policy/service-role/AmazonECSTaskExecutionRolePolicy
aws iam put-role-policy --role-name "$EXEC_ROLE" --policy-name read-youtube-key --policy-document \
  "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":\"ssm:GetParameters\",\"Resource\":\"$PARAM_ARN\"}]}"

INFRA_ROLE=$APP-ecs-infrastructure
role "$INFRA_ROLE" '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ecs.amazonaws.com"},"Action":"sts:AssumeRole"}]}'
aws iam attach-role-policy --role-name "$INFRA_ROLE" \
  --policy-arn arn:aws:iam::aws:policy/service-role/AmazonECSInfrastructureRoleforExpressGatewayServices

EXEC_ROLE_ARN=arn:aws:iam::$ACCOUNT:role/$EXEC_ROLE
INFRA_ROLE_ARN=arn:aws:iam::$ACCOUNT:role/$INFRA_ROLE

# GitHub Actions logs in with a short lived OIDC token, so no AWS keys live in GitHub.
# Only pushes to main of this repository can assume the deploy role.
OIDC_ARN=arn:aws:iam::$ACCOUNT:oidc-provider/token.actions.githubusercontent.com
if ! exists aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$OIDC_ARN"; then
  aws iam create-open-id-connect-provider --url https://token.actions.githubusercontent.com \
    --client-id-list sts.amazonaws.com > /dev/null
fi
echo "iam: GitHub OIDC provider"

DEPLOY_ROLE=$APP-github-deploy
role "$DEPLOY_ROLE" "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",
  \"Principal\":{\"Federated\":\"$OIDC_ARN\"},\"Action\":\"sts:AssumeRoleWithWebIdentity\",
  \"Condition\":{\"StringEquals\":{\"token.actions.githubusercontent.com:aud\":\"sts.amazonaws.com\",
  \"token.actions.githubusercontent.com:sub\":\"repo:$GITHUB_REPO:ref:refs/heads/main\"}}}]}"
aws iam put-role-policy --role-name "$DEPLOY_ROLE" --policy-name deploy --policy-document "{
  \"Version\":\"2012-10-17\",\"Statement\":[
    {\"Effect\":\"Allow\",\"Action\":\"ecr:GetAuthorizationToken\",\"Resource\":\"*\"},
    {\"Effect\":\"Allow\",\"Action\":[\"ecr:BatchCheckLayerAvailability\",\"ecr:BatchGetImage\",
      \"ecr:GetDownloadUrlForLayer\",\"ecr:InitiateLayerUpload\",\"ecr:UploadLayerPart\",
      \"ecr:CompleteLayerUpload\",\"ecr:PutImage\"],
     \"Resource\":\"arn:aws:ecr:$REGION:$ACCOUNT:repository/$APP\"},
    {\"Effect\":\"Allow\",\"Action\":[\"ecs:UpdateExpressGatewayService\",\"ecs:DescribeExpressGatewayService\",
      \"ecs:DescribeServices\",\"ecs:DescribeServiceDeployments\",\"ecs:ListServiceDeployments\",
      \"ecs:DescribeTaskDefinition\",\"ecs:RegisterTaskDefinition\",\"ecs:TagResource\"],\"Resource\":\"*\"},
    {\"Effect\":\"Allow\",\"Action\":\"iam:PassRole\",\"Resource\":[\"$EXEC_ROLE_ARN\",\"$INFRA_ROLE_ARN\"]}]}"
DEPLOY_ROLE_ARN=arn:aws:iam::$ACCOUNT:role/$DEPLOY_ROLE

# new roles take a few seconds before other services accept them
sleep 10

# ---------- image ----------
TAG=$(git rev-parse --short HEAD)
aws ecr get-login-password | docker login --username AWS --password-stdin "${ECR_URI%%/*}"
docker build -t "$ECR_URI:$TAG" -t "$ECR_URI:latest" .
docker push "$ECR_URI:$TAG"
docker push "$ECR_URI:latest"
echo "image: $ECR_URI:$TAG"

# ---------- ECS ----------
if [ "$(aws ecs describe-clusters --clusters "$APP" --query 'clusters[0].status' --output text 2>/dev/null)" != "ACTIVE" ]; then
  aws ecs create-cluster --cluster-name "$APP" > /dev/null
fi
echo "ecs: cluster $APP"

CONTAINER="{\"image\":\"$ECR_URI:$TAG\",\"containerPort\":$PORT,
  \"awsLogsConfiguration\":{\"logGroup\":\"$LOG_GROUP\",\"logStreamPrefix\":\"ecs\"},
  \"secrets\":[{\"name\":\"YOUTUBE_API_KEY\",\"valueFrom\":\"$PARAM_ARN\"}]}"
SERVICE_ARN=arn:aws:ecs:$REGION:$ACCOUNT:service/$APP/$APP

if exists aws ecs describe-express-gateway-service --service-arn "$SERVICE_ARN"; then
  aws ecs update-express-gateway-service --service-arn "$SERVICE_ARN" \
    --primary-container "$CONTAINER" > /dev/null
  echo "ecs: service updated to $TAG"
else
  aws ecs create-express-gateway-service --cluster "$APP" --service-name "$APP" \
    --execution-role-arn "$EXEC_ROLE_ARN" --infrastructure-role-arn "$INFRA_ROLE_ARN" \
    --health-check-path /health --primary-container "$CONTAINER" \
    --cpu "$CPU" --memory "$MEMORY" --cpu-architecture X86_64 \
    --scaling-target minTaskCount=1,maxTaskCount=2,autoScalingMetric=AVERAGE_CPU,autoScalingTargetValue=70 \
    > /dev/null
  echo "ecs: service created"
fi

echo
echo "Deploy role for GitHub Actions: $DEPLOY_ROLE_ARN"
echo "Service: $SERVICE_ARN"
echo "Endpoint (may take a few minutes to come up):"
aws ecs describe-express-gateway-service --service-arn "$SERVICE_ARN" \
  --query 'service.activeConfigurations[0].ingressPaths[0].endpoint' --output text || true
