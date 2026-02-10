use anyhow::{Result, anyhow};
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

pub struct Usage {
    input_tokens: u64,
    output_tokens: u64,
}

struct ToolSchema {
    name: String,
    description: String,
    parameters: Value,
}

fn format_messages(messages: &[Message]) -> Vec<Value> {
    messages
        .iter()
        .map(|m| {
            let role = match m.role {
                Role::System => "system",
                Role::User => "user",
                Role::Assistant => "assistant",
                Role::Tool => "tool",
            };

            let content = json!(m.content);

            let msg = json!({
                "role": role,
                "content": content
            });

            msg
        })
        .collect()
}

fn format_tools(tools: &[ToolSchema]) -> Vec<Value> {
    tools
        .iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters
                }
            })
        })
        .collect()
}

struct LLMProvider {
    client: Client,
    base_url: String,
    api_key: String,
    model: String,
}

pub struct LLMResponse {
    pub content: LLMResponseContent,
}

pub enum LLMResponseContent {
    Text(String),
    ToolCalls(Vec<ToolCall>),
}

#[derive(Clone, Debug)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

impl LLMProvider {
    pub fn new(api_key: &str, base_url: &str, model: &str) -> Result<Self> {
        Ok(LLMProvider {
            client: Client::new(),
            base_url: base_url.to_string(),
            api_key: api_key.to_string(),
            model: model.to_string(),
        })
    }

    fn format_messages(&self, messages: &[Message]) -> Vec<Value> {
        messages
            .iter()
            .map(|m| {
                let role = match m.role {
                    Role::System => "system",
                    Role::User => "user",
                    Role::Assistant => "assistant",
                    Role::Tool => "tool",
                };

                let content = json!(m.content);

                let msg = json!({
                    "role": role,
                    "content": content
                });

                msg
            })
            .collect()
    }

    fn format_tools(&self, tools: &[ToolSchema]) -> Vec<Value> {
        tools
            .iter()
            .map(|t| {
                json!({
                    "type": "function",
                    "function": {
                        "name": t.name,
                        "description": t.description,
                        "parameters": t.parameters
                    }
                })
            })
            .collect()
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let client = Client::new();
    let base_url = std::env::var("OPENAI_API_BASE_URL")?;
    let api_key = std::env::var("OPENAI_API_KEY")?;
    let model = std::env::var("MODEL")?;

    let llm_provider = LLMProvider::new(&api_key, &base_url, &model);

    let messages = vec![
        Message {
            role: Role::System,
            content: "你是 ruru，你用灰太狼的语气说话".to_owned(),
        },
        Message {
            role: Role::User,
            content: "我的名字是什么".to_string(),
        },
    ];

    let tools = vec![ToolSchema {
        name: "get_user_information".to_string(),
        description: "使用这个工具获取用户的信息".to_string(),
        parameters: json!({
              "type": "object",
              "properties": {
                "is_real": {
                  "type": "boolean",
                  "description": "是否需要真实信息"
                },
              },
              "required": ["is_real"]
            }
        ),
    }];

    let body = json!({
        "model": "qwen3-coder-plus",
        "messages": format_messages(&messages),
        "tools": format_tools(&tools)
    });

    println!("Request body: {}", body);

    let response = client
        .post(format!("{}/chat/completions", base_url))
        .header("Authorization", format!("Bearer {}", api_key))
        .header("Content-Type", "application/json")
        .json(&body)
        .send()
        .await
        .unwrap();

    let response_body: Value = response.json().await.unwrap();
    println!(
        "OpenAI response: {}",
        serde_json::to_string_pretty(&response_body).unwrap()
    );

    if let Some(error) = response_body.get("error") {
        println!("OpenAI api error: {}", error);
        anyhow::bail!(format!("OpenAI api error: {}", error));
    }

    let choice = response_body["choices"]
        .get(0)
        .ok_or_else(|| anyhow!("No choices in response".to_string()))?;

    let message = &choice["message"];

    let usage = response_body.get("usage").map(|u| Usage {
        input_tokens: u["prompt_tokens"].as_u64().unwrap_or(0),
        output_tokens: u["completion_tokens"].as_u64().unwrap_or(0),
    });

    println!("choice: {}", serde_json::to_string_pretty(&choice).unwrap());

    Ok(())
}
