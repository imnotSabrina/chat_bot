import { Component } from '@angular/core';
@Component({
  selector: 'app-root',
  templateUrl: 'app.component.html',
  styleUrls: ['app.component.scss'],
  standalone: false,
})
export class AppComponent {
  public appPages = [
    { title: 'Capturar Foto', url: '/capture-photo', icon: 'camera' },
    { title: 'Minhas Viagens', url: '/locations', icon: 'map' },
    { title: 'Sobre', url: '/folder/about', icon: 'information-circle' },
  ];
  public labels = [];
  constructor() {}
}
