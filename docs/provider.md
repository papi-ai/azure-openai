# Azure OpenAI

Azure OpenAI provider for PapiAI with AAD auth support.

## Installation

```bash
composer require papi-ai/azure-openai
```

## Usage

```php
use PapiAI\AzureOpenAI\AzureOpenAIProvider;
use PapiAI\Core\Message;

$provider = new AzureOpenAIProvider(
    apiKey: 'your-azure-api-key-or-aad-token',
    endpoint: 'https://myresource.openai.azure.com',
    deployment: 'gpt-4o',
);

$response = $provider->chat([
    Message::system('You are a helpful assistant.'),
    Message::user('Hello!'),
]);

echo $response->text;
```

Uses deployment-based URLs with `api-key` header authentication. Azure AD tokens are also supported.

## Embeddings

```php
$response = $provider->embed('Hello world', [
    'model' => 'text-embedding-ada-002',
]);

$vector = $response->first();
```

## Endpoint

Chat, streaming and tool calling go through the Responses API on Azure's v1 surface (`{endpoint}/openai/v1/responses`), with the deployment named as `model` in the body and no `api-version`. Embeddings stay on the deployment URL. Each request carries the full conversation (`store: false`).

## Capabilities

| Capability | Supported |
|---|---|
| Chat | Yes |
| Streaming | Yes |
| Tool calling | Yes |
| Vision | Yes |
| Structured output | Yes |
| Embeddings | Yes |

## Timeouts

A call is given up on after 10 seconds without a connection, or 600 seconds in all. A stream has
no total: it is given up on after 300 seconds of silence instead, so a long answer is never cut for
being long. Either way the provider throws `PapiAI\Core\Exception\TimeoutException`, a
`ProviderException`.

```php
use PapiAI\Core\Http\Timeouts;
use PapiAI\AzureOpenAI\AzureOpenAIProvider;

$provider = new AzureOpenAIProvider(
    apiKey: $apiKey,
    endpoint: $endpoint,
    deployment: $deployment,
    timeouts: new Timeouts(connect: 5, total: 120, idle: 60),
);
```

By name, the settings are `connect_timeout`, `timeout` and `stream_idle_timeout`, in seconds.

The requests themselves go through core's `TransportInterface`. Pass `transport:` to the constructor
to stand in for the network in a test; see
[The Transport](https://github.com/papi-ai/papi-core#the-transport) in papi-core.

## Creating It by Name

An application that picks its provider from configuration can build this one without naming
its class:

```php
use PapiAI\Core\Factory\ComposerDiscovery;
use PapiAI\Core\Factory\ProviderRegistry;

$registry = new ProviderRegistry(new ComposerDiscovery());

$provider = $registry->create('azure-openai', [
    'api_key' => $_ENV['AZURE_OPENAI_API_KEY'],
    'endpoint' => $_ENV['AZURE_OPENAI_ENDPOINT'],
    'deployment' => $_ENV['AZURE_OPENAI_DEPLOYMENT'],
]);
```

It takes `api_key` (required), `endpoint` (required), `deployment` (required), `api_version` and
`effort`. Anything it is not given falls back to the constructor's defaults, and a missing or
unknown setting throws `ConfigurationException` before any request is made.

## Requirements

- PHP 8.3+
- `ext-curl`
- `papi-ai/papi-core`, which Composer installs alongside
- An Azure OpenAI resource with a deployed model
