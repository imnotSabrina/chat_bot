# 📸 Travel Photos - App de Registro de Viagens

Aplicação Ionic Angular para registrar fotos de viagens com geolocalização automática.

## 🚀 Recursos

- ✅ **Side Menu** para navegação intuitiva
- 📷 **Câmera Nativa** - Capture fotos diretamente do dispositivo
- 🖼️ **Galeria** - Selecione fotos existentes
- 📍 **Geolocalização** - Localização automática ao capturar fotos
- 🗺️ **Mapa de Localizações** - Visualize todos os lugares visitados
- 💾 **Armazenamento Local** - Dados salvos no dispositivo
- 🎨 **Design Moderno** - Interface bonita com gradientes e animações

## 📋 Pré-requisitos

- Node.js 14+
- npm ou yarn
- Ionic CLI (`npm install -g @ionic/cli`)

## 🛠️ Instalação

```bash
# Navegar para o diretório do projeto
cd travel-photos

# Instalar dependências
npm install

# Iniciar servidor de desenvolvimento
ionic serve
```

A aplicação estará disponível em `http://localhost:8100`

## 📱 Estrutura do Projeto

```
travel-photos/
├── src/
│   ├── app/
│   │   ├── pages/
│   │   │   ├── capture-photo/     # Página de captura de fotos
│   │   │   └── locations/         # Página de localizações
│   │   ├── services/
│   │   │   └── photo-storage.ts   # Serviço de armazenamento
│   │   ├── app.component.ts       # Componente principal com menu
│   │   └── app-routing.module.ts  # Rotas da aplicação
│   └── global.scss                # Estilos globais
```

## 🎯 Funcionalidades

### 1. Capturar Foto
- Tire fotos usando a câmera do dispositivo
- Selecione fotos da galeria
- Adicione nome ao local
- Geolocalização automática
- Salve fotos com coordenadas

### 2. Minhas Viagens
- Visualize todas as localizações visitadas
- Veja quantas fotos foram tiradas em cada local
- Clique em um local para ver detalhes
- Abra localização no Google Maps
- Exclua fotos individuais
- Limpe todos os dados

## 🔌 Plugins Nativos Utilizados

- **@capacitor/camera** - Acesso à câmera e galeria
- **@capacitor/geolocation** - Obtenção de coordenadas GPS

## 📲 Build para Dispositivos

### Android

```bash
# Adicionar plataforma Android
ionic capacitor add android

# Build da aplicação
ionic build

# Sincronizar com Capacitor
ionic capacitor sync android

# Abrir no Android Studio
ionic capacitor open android
```

### iOS

```bash
# Adicionar plataforma iOS
ionic capacitor add ios

# Build da aplicação
ionic build

# Sincronizar com Capacitor
ionic capacitor sync ios

# Abrir no Xcode
ionic capacitor open ios
```

## ⚙️ Configurações Necessárias

### Permissões Android (android/app/src/main/AndroidManifest.xml)

```xml
<uses-permission android:name="android.permission.CAMERA" />
<uses-permission android:name="android.permission.READ_EXTERNAL_STORAGE"/>
<uses-permission android:name="android.permission.WRITE_EXTERNAL_STORAGE" />
<uses-permission android:name="android.permission.ACCESS_FINE_LOCATION" />
<uses-permission android:name="android.permission.ACCESS_COARSE_LOCATION" />
```

### Permissões iOS (ios/App/App/Info.plist)

```xml
<key>NSCameraUsageDescription</key>
<string>Precisamos acessar sua câmera para tirar fotos das viagens</string>
<key>NSPhotoLibraryUsageDescription</key>
<string>Precisamos acessar sua galeria para selecionar fotos</string>
<key>NSLocationWhenInUseUsageDescription</key>
<string>Precisamos da sua localização para registrar onde as fotos foram tiradas</string>
```

## 🎨 Personalização

### Cores do Tema (src/global.scss)

```scss
:root {
  --ion-color-primary: #667eea;
  --ion-color-secondary: #764ba2;
}
```

## 🧪 Testes

```bash
# Executar testes unitários
npm run test

# Executar testes e2e
npm run e2e
```

## 📦 Build de Produção

```bash
# Build otimizado
ionic build --prod

# Build e sincronizar com plataformas nativas
ionic capacitor sync
```

## 🐛 Troubleshooting

### Câmera não funciona no navegador
- A câmera nativa só funciona em dispositivos reais ou emuladores
- No navegador, use a opção "Galeria" para testar

### Geolocalização não funciona
- Certifique-se de que as permissões estão concedidas
- No navegador, permita acesso à localização quando solicitado
- Em dispositivos, verifique as configurações de localização

### Fotos não aparecem
- Verifique o console do navegador para erros
- Limpe o localStorage: `localStorage.clear()`
- Recarregue a aplicação

## 📄 Licença

Este projeto é open source e está disponível sob a licença MIT.

## 👨‍💻 Desenvolvimento

Desenvolvido com:
- Ionic Framework 8
- Angular 18
- Capacitor 6
- TypeScript

## 🤝 Contribuindo

Contribuições são bem-vindas! Sinta-se à vontade para abrir issues e pull requests.

## 📞 Suporte

Para dúvidas e suporte:
- Documentação Ionic: https://ionicframework.com/docs
- Documentação Capacitor: https://capacitorjs.com/docs

---

**Desenvolvido com ❤️ usando Ionic Framework**
