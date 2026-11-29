# Azure OpenAI Provider for PapiAI

[![CI](https://github.com/papi-ai/azure-openai/workflows/CI/badge.svg)](https://github.com/papi-ai/azure-openai/actions?query=workflow%3ACI) [![Latest Version](https://img.shields.io/packagist/v/papi-ai/azure-openai.svg)](https://packagist.org/packages/papi-ai/azure-openai) [![Total Downloads](https://img.shields.io/packagist/dt/papi-ai/azure-openai.svg)](https://packagist.org/packages/papi-ai/azure-openai) [![PHP Version](https://img.shields.io/packagist/php-v/papi-ai/azure-openai.svg)](https://packagist.org/packages/papi-ai/azure-openai) [![License](https://img.shields.io/packagist/l/papi-ai/azure-openai.svg)](https://packagist.org/packages/papi-ai/azure-openai)

Azure OpenAI provider with AAD auth support for the PapiAI agent library.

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

## Embeddings

```php
$response = $provider->embed('Hello world', [
    'model' => 'text-embedding-ada-002',
]);

$vector = $response->first();
```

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

## License

MIT
