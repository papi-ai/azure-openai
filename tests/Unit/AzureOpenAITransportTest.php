<?php

/*
 * This file is part of PapiAI,
 * A simple but powerful PHP library for building AI agents.
 *
 * (c) Marcello Duarte <marcello.duarte@gmail.com>
 *
 * For the full copyright and license information, please view the LICENSE
 * file that was distributed with this source code.
 */

declare(strict_types=1);

use PapiAI\AzureOpenAI\AzureOpenAIProvider;
use PapiAI\Core\Contracts\TransportInterface;
use PapiAI\Core\Exception\ProviderException;
use PapiAI\Core\Exception\TimeoutException;
use PapiAI\Core\Exception\TransportException;
use PapiAI\Core\Http\HttpRequest;
use PapiAI\Core\Http\HttpResponse;
use PapiAI\Core\Http\HttpStream;
use PapiAI\Core\Message;

class AzureOpenAIRecordingTransport implements TransportInterface
{
    /** @var list<HttpRequest> */
    public array $sent = [];

    /** @var list<HttpRequest> */
    public array $streamed = [];

    public function __construct(private readonly HttpResponse|HttpStream|TransportException $outcome)
    {
    }

    public function send(HttpRequest $request): HttpResponse
    {
        $this->sent[] = $request;

        return $this->outcome instanceof HttpResponse ? $this->outcome : throw $this->outcome;
    }

    public function stream(HttpRequest $request): HttpStream
    {
        $this->streamed[] = $request;

        return $this->outcome instanceof HttpStream ? $this->outcome : throw $this->outcome;
    }
}

describe('AzureOpenAIProvider transport', function () {
    it('sends its requests through the transport it is given', function () {
        $transport = new AzureOpenAIRecordingTransport(new HttpResponse(500, '{"error":{"message":"The service is down"}}'));
        $provider = new AzureOpenAIProvider('test-key', 'https://example.openai.azure.com', 'a-deployment', transport: $transport);

        expect(fn () => $provider->chat([Message::user('Hi')]))->toThrow(ProviderException::class);
        expect($transport->sent)->toHaveCount(1);
        expect($transport->sent[0]->method)->toBe('POST');
        expect(json_decode((string) $transport->sent[0]->body, true))->toBeArray();
        expect($transport->streamed)->toBe([]);
    });

    it('asks for a stream when it streams, and reads a refusal whole', function () {
        $transport = new AzureOpenAIRecordingTransport(new HttpStream(500, [], ['{"error":{"mess', 'age":"The service is down"}}']));
        $provider = new AzureOpenAIProvider('test-key', 'https://example.openai.azure.com', 'a-deployment', transport: $transport);

        expect(fn () => iterator_to_array($provider->stream([Message::user('Hi')]), false))->toThrow(ProviderException::class);
        expect($transport->streamed)->toHaveCount(1);
        expect($transport->sent)->toBe([]);
    });

    it('reads a stream no further than it is asked to', function () {
        $read = 0;
        $pieces = (function () use (&$read): Generator {
            foreach ([": one\n\n", ": two\n\n", ": three\n\n"] as $piece) {
                ++$read;

                yield $piece;
            }
        })();
        $transport = new AzureOpenAIRecordingTransport(new HttpStream(200, [], $pieces));
        $provider = new AzureOpenAIProvider('test-key', 'https://example.openai.azure.com', 'a-deployment', transport: $transport);

        $chunks = $provider->stream([Message::user('Hi')]);
        $before = $read;
        iterator_to_array($chunks, false);

        expect($before)->toBe(0);
        expect($read)->toBe(3);
    });

    it('tells a stream that broke midway as its own failure', function () {
        $pieces = (function (): Generator {
            yield ": still here\n\n";

            throw new TransportException('Connection reset by peer');
        })();
        $transport = new AzureOpenAIRecordingTransport(new HttpStream(200, [], $pieces));
        $provider = new AzureOpenAIProvider('test-key', 'https://example.openai.azure.com', 'a-deployment', transport: $transport);

        expect(fn () => iterator_to_array($provider->stream([Message::user('Hi')]), false))->toThrow(
            ProviderException::class,
            'The request to provider "azure-openai" failed: Connection reset by peer.',
        );
    });

    it('tells a request that got no answer as its own failure', function () {
        $transport = new AzureOpenAIRecordingTransport(new TransportException('Could not resolve host: api.example.test'));
        $provider = new AzureOpenAIProvider('test-key', 'https://example.openai.azure.com', 'a-deployment', transport: $transport);

        expect(fn () => $provider->chat([Message::user('Hi')]))->toThrow(
            ProviderException::class,
            'The request to provider "azure-openai" failed: Could not resolve host: api.example.test.',
        );
    });

    it('tells a timeout of the transport as its own timeout', function () {
        $transport = new AzureOpenAIRecordingTransport(new TransportException('Operation timed out', timedOut: true));
        $provider = new AzureOpenAIProvider('test-key', 'https://example.openai.azure.com', 'a-deployment', transport: $transport);

        expect(fn () => $provider->chat([Message::user('Hi')]))->toThrow(TimeoutException::class, 'The request to provider "azure-openai" timed out');
    });
});
